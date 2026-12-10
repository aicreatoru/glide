"""Cadence detection and retiming planner.

Method:
  1. split the clip into shots at scene cuts and deliberate freeze frames,
  2. measure a repeating per-frame motion cadence inside each shot,
  3. turn that cadence into the *true* time each frame represents,
  4. resample onto an even grid: copy frames that already sit on it, synthesise the rest.

The cadence period is auto-detected (2..8 frames). Everything is plain numpy so it is easy
to inspect and tweak.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .metrics import FlowStats


@dataclass
class Options:
    exact_dup: float = 0.5
    cut_threshold: float = 50.0
    color_cut: float = 0.25
    color_cut_jump: float = 2.5
    residual_cut: float = 20.0
    residual_cut_jump: float = 4.0
    beat_window: int = 8
    beat_clean: float = 0.25
    snap: float = 0.25
    freeze_length: int = 3
    protect_freezes: bool = True
    max_mix_motion: float = 32.0
    max_mix_bad: float = 0.10
    max_mix_residual_p95: float = 18.0
    post_gate_factor: float = 1.3
    post_gate_slack: float = 4.0
    limited_held_fraction: float = 0.3
    limited_regularity: float = 0.7
    flat_shot: float = 0.55
    periods: tuple = (2, 3, 4, 5, 6, 8)   # candidate cadence periods


@dataclass
class Shot:
    id: int
    start: int
    end: int
    is_freeze: bool = False
    is_limited: bool = False
    is_flat: bool = False
    period: int = 4
    profile: list | None = None
    jitter: float = 0.0
    hitches: int = 0
    median_step: float = 0.0
    mix_count: int = 0
    gated: int = 0
    enabled: bool = True


@dataclass
class Plan:
    entries: list               # per output frame: ("copy", src) or ("mix", a, b, phase)
    shots: list
    cuts: list
    hitch_frames: list
    gated: int
    targets: list = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "frames": len(self.entries),
            "interpolated": len(self.targets),
            "gated": self.gated,
            "cuts": self.cuts,
            "hitches": len(self.hitch_frames),
            "shots": [asdict(s) for s in self.shots],
        }


def _reflect(x: np.ndarray, pad: int) -> np.ndarray:
    n = len(x)
    idx = np.arange(-pad, n + pad)
    for _ in range(4):
        idx = np.where(idx < 0, -idx, idx)
        idx = np.where(idx >= n, 2 * n - 2 - idx, idx)
    return x[np.clip(idx, 0, n - 1)]


def base_tempo(x, period: int = 4) -> np.ndarray:
    """Centered moving average over one cadence period (cancels the cadence, keeps the tempo)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return x
    if n == 1:
        return x + 1e-3
    half = period // 2 + 1
    xp = _reflect(x, half)
    c = np.concatenate([[0.0], np.cumsum(xp)])

    def box(lo, hi):  # inclusive offsets relative to i
        i = np.arange(n) + half
        return (c[i + hi + 1] - c[i + lo]) / (hi - lo + 1)

    if period % 2 == 0:
        h = period // 2
        out = 0.5 * (box(-h, h - 1) + box(-h + 1, h))
    else:
        h = period // 2
        out = box(-h, h)
    return out + 1e-3


def detect_cuts(diffs, color, resid, o: Options) -> list:
    n = len(diffs)
    cuts = []
    if n < 3:
        return cuts
    d = np.asarray(diffs)

    def nmed(arr, i):
        lo, hi = max(1, i - 4), min(n - 1, i + 4)
        vals = [arr[j] for j in range(lo, hi + 1) if j != i and d[j] >= o.exact_dup]
        return float(np.median(vals)) if vals else 0.0

    for i in range(1, n):
        if d[i] < o.exact_dup:
            continue
        hard = d[i] > o.cut_threshold
        col = color[i] > o.color_cut and color[i] > o.color_cut_jump * (nmed(color, i) + 0.02)
        res = resid[i] > o.residual_cut and resid[i] > o.residual_cut_jump * (nmed(resid, i) + 1.0)
        if hard or col or res:
            cuts.append(i)
    return cuts


def detect_freezes(diffs, o: Options):
    if not o.protect_freezes:
        return [], []
    bounds, ranges = [], []
    n = len(diffs)
    min_t = max(2, o.freeze_length - 1)
    i = 1
    while i < n:
        if diffs[i] < o.exact_dup:
            j = i
            while j < n and diffs[j] < o.exact_dup:
                j += 1
            if j - i >= min_t:
                bounds += [i - 1, j]
                ranges.append((i - 1, j))
            i = j
        else:
            i += 1
    return bounds, ranges


def find_hitches(steps, s, e, period=4) -> list:
    ln = e - (s + 1)
    if ln < 8:
        return []
    raw = np.asarray(steps[s + 1:e], dtype=np.float64)
    non_tiny = raw[raw > 0.05]
    med = np.median(non_tiny) if len(non_tiny) else np.median(raw)
    capped = np.minimum(raw, max(1.0, med * 3.0))
    g = base_tempo(capped, period)
    return [s + 1 + k for k in range(ln) if g[k] > 0.3 and raw[k] < 0.2 * g[k]]


def jitter(steps, s, e, period=4) -> float:
    ln = e - (s + 1)
    if ln < 8:
        return 0.0
    x = np.asarray(steps[s + 1:e], dtype=np.float64)
    if x.mean() < 0.05:
        return 0.0
    g = base_tempo(x, period)
    return float(np.mean(np.abs(x / g - 1)))


def _profile_for_period(steps, s, e, period, o: Options):
    """Local per-phase cadence profiles (one per step) and the shot-level median profile."""
    x = np.asarray(steps[s + 1:e], dtype=np.float64)
    ln = len(x)
    rel = x / base_tempo(x, period)
    win = max(period, o.beat_window)
    phase_of = (np.arange(ln) + s + 1) % period
    locals_ = np.ones((ln, period))
    for j in range(ln):
        lo, hi = max(0, j - win), min(ln - 1, j + win)
        seg, ph = rel[lo:hi + 1], phase_of[lo:hi + 1]
        prof = np.array([np.median(seg[ph == p]) if np.any(ph == p) else 1.0 for p in range(period)])
        m = prof.mean()
        locals_[j] = prof / m if m > 1e-6 else 1.0
    shot = np.median(locals_, axis=0)
    shot = shot / shot.mean() if shot.mean() > 1e-6 else np.ones(period)
    return locals_, shot, phase_of


def measure_cadence(steps, s, e, o: Options, period: int | None = None):
    """Returns durations (true time per step), period, shot profile, median step, hitches, jitter."""
    ln = e - (s + 1)
    if ln <= 0:
        return [], 4, None, 0.0, [], 0.0
    x = np.asarray(steps[s + 1:e], dtype=np.float64)
    med = float(np.median(x))

    # pick the cadence period: strongest shot-level deviation; prefer the smallest period that
    # explains >= 80% of the best one (a 2-frame pattern also shows up at 4, 6, 8)
    candidates = [period] if period else list(o.periods)
    scored = []
    if ln >= 8:
        for p in candidates:
            if ln < 2 * p:
                continue
            loc, shot, ph = _profile_for_period(steps, s, e, p, o)
            scored.append((p, float(np.max(np.abs(shot - 1))), loc, shot, ph))
    if scored:
        best = max(sc[1] for sc in scored)
        chosen = min((sc for sc in scored if sc[1] >= 0.8 * best), key=lambda sc: sc[0])
    else:
        chosen = None
    p = chosen[0] if chosen else (period or 4)

    hitches = find_hitches(steps, s, e, p)
    jit = jitter(steps, s, e, p)
    ones = [1.0] * ln
    if ln < 8 or (med < 0.05 and not hitches) or chosen is None:
        return ones, p, None, med, hitches, jit

    _, dev, loc, shot, ph = chosen
    if dev < o.beat_clean * 0.72 and not hitches:
        return ones, p, shot.tolist(), med, hitches, jit   # clean shot: leave alone

    durations = []
    for j in range(ln):
        prof = loc[j]
        if np.max(np.abs(prof - 1)) >= o.beat_clean:
            durations.append(float(prof[ph[j]]))
        else:
            durations.append(1.0)
    return durations, p, shot.tolist(), med, hitches, jit


def is_limited_animation(diffs, steps, flat, s, e, o: Options) -> bool:
    ln = e - s - 1
    if ln < 8:
        return False
    held = lambda i: diffs[i] < o.exact_dup or (steps[i] < 0.3 and diffs[i] < 2.0)
    held_count, durs, cur = 0, [], 1
    for i in range(s + 1, e):
        if held(i):
            held_count += 1
            cur += 1
        else:
            durs.append(cur)
            cur = 1
    frac = held_count / ln
    if len(durs) > 1:
        durs = durs[1:]
    if len(durs) >= 3:
        regular = sum(1 for d in durs if 2 <= d <= 4)
        if frac >= o.limited_held_fraction and regular / len(durs) >= o.limited_regularity:
            return True
    if flat:
        seg = flat[max(0, s):min(len(flat), e)]
        if seg and np.mean(seg) >= o.flat_shot and frac >= o.limited_held_fraction:
            return True
    return False


def mix_allowed(a, b, motion: list, strict: bool, o: Options) -> bool:
    if not motion or b <= a:
        return True
    k = 0.5 if strict else 1.0
    for i in range(a + 1, min(b, len(motion) - 1) + 1):
        m: FlowStats = motion[i]
        if (m.motion_p95 > o.max_mix_motion * k or m.bad_fraction > o.max_mix_bad * k
                or m.residual_p95 > o.max_mix_residual_p95 * k):
            return False
    return True


def frame_acceptable(ab: FlowStats, am: FlowStats, mb: FlowStats, o: Options) -> bool:
    limit = max(ab.residual_p95 * o.post_gate_factor, ab.residual_p95 + o.post_gate_slack)
    if max(am.residual_p95, mb.residual_p95) > limit:
        return False
    if max(am.bad_fraction, mb.bad_fraction) > ab.bad_fraction + 0.08:
        return False
    return True


def build_plan(m, o: Options, force_period: int | None = None) -> Plan:
    diffs, steps = m.diffs, m.steps
    n = len(diffs)
    cuts = detect_cuts(diffs, m.color_diffs, m.residuals, o)
    fb, franges = detect_freezes(diffs, o)
    bounds = sorted({0, n, *cuts, *fb})
    entries = [None] * n
    shots, hitch_frames, total_gated = [], [], 0

    for sid in range(len(bounds) - 1):
        s, e = bounds[sid], bounds[sid + 1]
        if e <= s:
            continue
        freeze = any(s >= fs and e <= fe for fs, fe in franges)
        limited = (not freeze) and is_limited_animation(diffs, steps, m.flatness, s, e, o)
        untouched = freeze or limited
        flat = (not untouched) and bool(m.flatness) and np.mean(m.flatness[s:e]) >= o.flat_shot

        if untouched:
            durations, period, prof, med, hitches, jit = [1.0] * max(0, e - s - 1), 4, None, 0.0, [], 0.0
        else:
            durations, period, prof, med, hitches, jit = measure_cadence(steps, s, e, o, force_period)
            hitch_frames += hitches

        L = e - s
        zeit = np.zeros(L)
        for k in range(1, L):
            zeit[k] = zeit[k - 1] + (durations[k - 1] if k - 1 < len(durations) else 1.0)
        zeit += np.median(np.arange(L) - zeit)

        shot = Shot(id=sid, start=s, end=e, is_freeze=freeze, is_limited=limited, is_flat=bool(flat),
                    period=period, profile=prof, jitter=jit, hitches=len(hitches), median_step=med,
                    enabled=not untouched)
        for j in range(s, e):
            if untouched:
                entries[j] = ("copy", j)
                continue
            t = j - s
            if t <= zeit[0]:
                entries[j] = ("copy", s); continue
            if t >= zeit[-1]:
                entries[j] = ("copy", e - 1); continue
            dist = np.abs(zeit - t)
            k = int(np.argmin(dist))
            if dist[k] < o.snap:
                entries[j] = ("copy", s + k); continue
            a = int(np.max(np.nonzero(zeit <= t)[0]))
            b = int(np.min(np.nonzero(zeit > t)[0]))
            span = zeit[b] - zeit[a]
            if span <= 1e-6 or a == b:
                entries[j] = ("copy", s + a); continue
            raw = (t - zeit[a]) / span
            if not mix_allowed(s + a, s + b, m.motion, flat, o):
                entries[j] = ("copy", s + (a if raw < 0.5 else b))
                shot.gated += 1
                continue
            entries[j] = ("mix", s + a, s + b, float(min(0.98, max(0.02, raw))))
            shot.mix_count += 1
        total_gated += shot.gated
        shots.append(shot)

    for j in range(n):
        if entries[j] is None:
            entries[j] = ("copy", j)
    targets = [j for j, en in enumerate(entries) if en[0] == "mix"]
    return Plan(entries, shots, cuts, hitch_frames, total_gated, targets)


def evaluate(shots: list, steps_after, o: Options) -> dict:
    """Re-measure hitches / jitter of a rendered clip on the original shot boundaries."""
    hitches, jb, ja, cnt, per = 0, 0.0, 0.0, 0, []
    for sh in shots:
        if sh.is_freeze or sh.is_limited or sh.end - sh.start < 9:
            per.append({"shot": sh.id, "hitches": 0, "jitter": 0.0})
            continue
        e = min(sh.end, len(steps_after))
        h = find_hitches(steps_after, sh.start, e, sh.period)
        jt = jitter(steps_after, sh.start, e, sh.period)
        hitches += len(h)
        if sh.median_step >= 0.05:
            jb += sh.jitter; ja += jt; cnt += 1
        per.append({"shot": sh.id, "hitches": len(h), "jitter": jt})
    return {"hitches_after": hitches, "jitter_before": jb / cnt if cnt else 0.0,
            "jitter_after": ja / cnt if cnt else 0.0, "shots": per}
