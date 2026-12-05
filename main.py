"""Vibration trend classifier.

Reads one machine's vibration history (timestamps in days, amplitudes) and
labels the trend: sustained_rise, step_stable, spike_recovery, no_change or
insufficient_data, plus the onset time of a confirmed change.

Pipeline (see solve): floor detection separates the active readings from
the inactive floor; the analysis then works on the log of the active
readings, after isolated single-reading glitches are dropped. A
two-segment split scan finds the strongest level change; the spike,
sustained-rise and step shapes are tested against it in that order, and a
candidate change is reported only if it satisfies the confirmation rules
(enough active readings, spanning enough days, on both sides of the
onset). The insufficient-data rules are checked first and take precedence
over every shape test.
"""
import json, math, os
from statistics import median

def med(a):
    return median(a)

def _med_range(s, a, b):
    m = (a + b - 1) / 2.0
    lo = int(math.floor(m)); hi = int(math.ceil(m))
    if lo == hi:
        return s[lo]
    return (s[lo] + s[hi]) / 2.0

def _q_range(s, a, b, p):
    if b - a <= 1:
        return s[a]
    idx = a + p * (b - a - 1)
    lo = int(math.floor(idx)); hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)

def floor_threshold(v):
    s = sorted(v)
    n = len(s)
    best = None
    for i in range(n - 1):
        nlo = i + 1
        nhi = n - nlo
        if nhi < 3:
            break
        if nlo > 0.95 * n:
            break
        if s[i + 1] / s[i] < 1.4:
            continue
        med_lo = _med_range(s, 0, nlo)
        med_hi = _med_range(s, nlo, n)
        if med_lo <= 0 or med_hi / med_lo < 3.2:
            continue
        if nlo >= 3 and _q_range(s, 0, nlo, 0.9) > 2.0 * med_lo:
            continue
        best = s[i]
    return best

def deglitch(y):
    # isolated single-reading glitch: deviates >1.0 (log) from BOTH neighbours
    # while the neighbours agree with each other
    n = len(y)
    keep = [True] * n
    for i in range(n):
        if i == 0 or i == n - 1:
            continue
        if abs(y[i] - y[i - 1]) > 1.0 and abs(y[i] - y[i + 1]) > 1.0 \
                and abs(y[i + 1] - y[i - 1]) < 0.65:
            keep[i] = False
    return keep

def sigma_diff(y):
    # Robust noise scale of the log series, from the MAD of its first
    # differences: 1.4826 makes the MAD a consistent estimator of the
    # standard deviation for normal data, and sqrt(2 * step) undoes the
    # variance growth of a difference taken `step` readings apart.
    if len(y) < 3:
        return 0.05
    step = 1 if len(y) <= 6000 else (len(y) // 3000)
    diffs = [y[i + step] - y[i] for i in range(0, len(y) - step, step)]
    med_diff = med(diffs)
    mad = med([abs(x - med_diff) for x in diffs])
    sigma = 1.4826 * mad / math.sqrt(2.0 * step)
    return max(sigma, 0.01)

class PS:
    """Prefix sums over (t, y): sy/syy/st/stt/sty let any interval's slope
    and its SSE under a constant or a fitted line be answered in O(1),
    which is what makes the exhaustive split scans below cheap."""
    def __init__(self, t, y):
        n = len(y)
        self.t = t; self.y = y; self.n = n
        self.sy = [0.0] * (n + 1); self.syy = [0.0] * (n + 1)
        self.st = [0.0] * (n + 1); self.stt = [0.0] * (n + 1); self.sty = [0.0] * (n + 1)
        for i in range(n):
            self.sy[i + 1] = self.sy[i] + y[i]
            self.syy[i + 1] = self.syy[i] + y[i] * y[i]
            self.st[i + 1] = self.st[i] + t[i]
            self.stt[i + 1] = self.stt[i] + t[i] * t[i]
            self.sty[i + 1] = self.sty[i] + t[i] * y[i]
    def slope(self, a, b):
        n = b - a
        if n < 2:
            return 0.0
        st = self.st[b] - self.st[a]; sy = self.sy[b] - self.sy[a]
        stt = self.stt[b] - self.stt[a]; sty = self.sty[b] - self.sty[a]
        den = n * stt - st * st
        if den <= 0:
            return 0.0
        return (n * sty - st * sy) / den
    def sse_const(self, a, b):
        n = b - a
        s = self.sy[b] - self.sy[a]
        return (self.syy[b] - self.syy[a]) - s * s / n
    def sse_line(self, a, b):
        n = b - a
        if n < 3:
            return self.sse_const(a, b)
        st = self.st[b] - self.st[a]; sy = self.sy[b] - self.sy[a]
        stt = self.stt[b] - self.stt[a]; sty = self.sty[b] - self.sty[a]
        syy = self.syy[b] - self.syy[a]
        den = n * stt - st * st
        if den <= 0:
            return self.sse_const(a, b)
        bb = (n * sty - st * sy) / den
        aa = (sy - bb * st) / n
        return syy - aa * sy - bb * sty

def _split_scan(ps, a, b, kmin, upward):
    n = b - a
    if n < 2 * kmin:
        return None
    best = None
    tot_y = ps.sy[b] - ps.sy[a]; tot_yy = ps.syy[b] - ps.syy[a]
    for k in range(a + kmin, b - kmin + 1):
        n1 = k - a; n2 = b - k
        s1 = ps.sy[k] - ps.sy[a]; s2 = tot_y - s1
        m1 = s1 / n1; m2 = s2 / n2
        if upward and m2 <= m1:
            continue
        if not upward and m1 <= m2:
            continue
        ss = (ps.syy[k] - ps.syy[a] - s1 * s1 / n1) + (tot_yy - (ps.syy[k] - ps.syy[a]) - s2 * s2 / n2)
        var = ss / (n - 2) if n > 2 else 0.0
        diff = (m2 - m1) if upward else (m1 - m2)
        stat = 1e6 if var <= 1e-12 else diff / math.sqrt(var * (1.0 / n1 + 1.0 / n2))
        if best is None or stat > best[0]:
            best = (stat, k)
    return best

def best_up_split(ps, a, b, kmin=5):
    return _split_scan(ps, a, b, kmin, True)

def best_down_split(ps, a, b, kmin=3):
    return _split_scan(ps, a, b, kmin, False)

def rise_onset(ts, ys, sig):
    """Onset of a sustained rise: first index whose preceding 12 readings form
    a stable plateau (two consecutive 6-reading medians agree, and the plateau
    is not a dip below the level 12-24 readings back) and which then departs
    upward over some horizon (8/16/24 readings) and keeps rising without ever
    falling back. Refined by level crossing against the plateau level.
    Returns onset time or None."""
    ns = len(ys)
    if ns < 26:
        return None
    stab = max(0.07, 1.6 * sig)
    dep = max(0.13, 2.8 * sig)
    suf_min = [0.0] * (ns + 1)
    suf_min[ns] = float("inf")
    for i in range(ns - 1, -1, -1):
        suf_min[i] = ys[i] if ys[i] < suf_min[i + 1] else suf_min[i + 1]

    def fires(j):
        b1 = med(ys[j - 6:j])
        b2 = med(ys[j - 12:j - 6])
        if abs(b1 - b2) > stab:
            return None
        back = ys[max(0, j - 24):j - 12]
        if len(back) >= 6 and med(back) > b1 + max(0.12, 2.5 * sig):
            return None
        if suf_min[j] < b1 - max(0.05, sig):
            return None
        for h in (8, 16, 24):
            if j + h > ns:
                break
            a1 = med(ys[j:j + h])
            if a1 - b1 < dep:
                continue
            if j + 2 * h <= ns:
                if med(ys[j + h:j + 2 * h]) < a1 + 0.25 * dep:
                    continue
            elif ns - (j + h) >= 4:
                if med(ys[j + h:]) < a1 - 0.05:
                    continue
            thr = b1 + max(0.03, 0.9 * sig)
            last = None
            for i in range(max(0, j - 6), min(ns - 1, j + h)):
                if ys[i] <= thr:
                    last = i
            if last is None:
                return ts[j]
            tau = (ts[last] + ts[last + 1]) / 2.0
            if last - j > 6:
                # gentle rise: level crossing is biased late by noise; use the
                # intersection of the post-departure trend line with the plateau
                e2 = min(ns, j + 2 * h)
                if e2 - j >= 8:
                    mt = sum(ts[j:e2]) / (e2 - j)
                    my = sum(ys[j:e2]) / (e2 - j)
                    num = sum((ts[i] - mt) * (ys[i] - my) for i in range(j, e2))
                    den = sum((ts[i] - mt) ** 2 for i in range(j, e2))
                    if den > 0 and num > 0:
                        sl2 = num / den
                        tc = mt + (b1 - my) / sl2
                        lo_t = ts[max(0, j - 6)]
                        hi_t = ts[min(ns - 1, j + h)]
                        if lo_t <= tc <= hi_t and tc < tau:
                            tau = tc
            return tau
        return None

    stride = 1 if ns <= 3000 else max(2, ns // 1500)
    if stride == 1:
        for j in range(12, ns - 8):
            r = fires(j)
            if r is not None:
                return r
        return None
    for j0 in range(12, ns - 8, stride):
        if fires(j0) is not None:
            for j in range(max(12, j0 - stride), j0 + 1):
                r = fires(j)
                if r is not None:
                    return r
            return fires(j0)
    return None

def solve(t, v):
    n_all = len(t)
    T = floor_threshold(v)
    if T is None:
        act = list(range(n_all))
    else:
        act = [i for i in range(n_all) if v[i] > T]
    ta = [t[i] for i in act]
    va = [v[i] for i in act]
    na = len(act)
    # Insufficient-data rule A: fewer than 15 active readings can never
    # confirm a change, whatever shape the series appears to have.
    if na < 15:
        return ("insufficient_data", None)
    # Insufficient-data rule B: the active readings must also span at
    # least 14 days from first to last.
    if ta[-1] - ta[0] < 14.0:
        return ("insufficient_data", None)
    ya = [math.log(x) for x in va]
    keep = deglitch(ya)
    ts = [ta[i] for i in range(na) if keep[i]]
    ys = [ya[i] for i in range(na) if keep[i]]
    ns = len(ys)
    if ns < 12:
        return ("no_change", None)
    sig = sigma_diff(ys)
    ps = PS(ts, ys)

    def pre_ok(tau):
        pre = [x for x in ta if x < tau]
        return len(pre) >= 6 and (pre[-1] - pre[0]) >= 10.0

    def post_ok(tau):
        post = [x for x in ta if x >= tau]
        return len(post) >= 7 and (post[-1] - post[0]) >= 14.0

    def refine_boundary(k):
        best = None
        for kk in range(max(5, k - 8), min(ns - 5, k + 8) + 1):
            con = med(ys[kk:kk + 5]) - med(ys[kk - 5:kk]) - 0.01 * abs(kk - k)
            if best is None or con > best[0]:
                best = (con, kk)
        return best[1] if best else k

    bs = best_up_split(ps, 0, ns, kmin=5)
    change = None
    if bs is not None:
        stat, k = bs
        k = refine_boundary(k)
        L1 = med(ys[:k]); L2 = med(ys[k:])
        d = L2 - L1
        se = sig * math.sqrt(1.0 / k + 1.0 / (ns - k)) * 1.25
        z = d / se if se > 0 else 0.0
        tau = (ts[k - 1] + ts[k]) / 2.0
        kind = None
        # spike structure first: a pure spike has post median ~= baseline, so
        # it must not be gated behind the step-style d/z test
        bd = best_down_split(ps, k, ns, kmin=3)
        if bd is not None:
            stat2, k2 = bd
            if k2 - k >= 3 and ns - k2 >= 5 and ts[k2 - 1] - ts[k] >= 1.0:
                Lmid = med(ys[k:k2]); L3 = med(ys[k2:])
                # wander guard: if the pre segment already sustains the
                # spike's level somewhere, this is regime wander, not a spike
                pre_visit = False
                if k >= 5:
                    thr_v = L1 + 0.6 * (Lmid - L1)
                    for i0 in range(0, k - 4):
                        if med(ys[i0:i0 + 5]) >= thr_v:
                            pre_visit = True
                            break
                if (not pre_visit
                        and Lmid - L1 >= max(0.15, 3.0 * sig)
                        and (L3 - L1) <= 0.4 * (Lmid - L1)
                        and (L3 - L1) <= max(0.12, 2.2 * sig)):
                    seg = ys[k:k2]
                    transient = False
                    if len(seg) >= 3:
                        mx = max(seg)
                        h = len(seg) // 2
                        dec = med(seg[h:]) < med(seg[:h]) - 0.5 * (mx - L1)
                        if seg[0] >= mx - 0.05 and dec:
                            transient = True
                    if not transient:
                        kind = "spike_recovery"
        if kind is None and d >= 0.09 and z >= 5.0:
            sl = ps.slope(k, ns)
            rise_amt = sl * (ts[-1] - ts[k]) if sl > 0 else 0.0
            post = ys[k:]
            h3 = max(1, len(post) // 3)
            late_early = med(post[-h3:]) - med(post[:h3])
            is_rise = rise_amt >= 0.20 and late_early >= 0.15
            if not is_rise and k >= 15:
                stage_level = med(ys[k - 10:k])
                base_level = med(ys[:k - 10])
                if stage_level - base_level >= 0.15:
                    is_rise = True
            if not is_rise and d < 0.5 and k >= 20:
                # wander guard: for modest steps, if the pre segment (away
                # from the boundary) already sustained ~the post level in two
                # separate stretches, this is regime wander, not a step
                thr_v = L1 + 0.75 * d
                lim = k - max(10, k // 6)
                hits = []
                for i0 in range(0, lim - 4):
                    if med(ys[i0:i0 + 5]) >= thr_v:
                        if not hits or i0 - hits[-1] >= 15:
                            hits.append(i0)
                if len(hits) >= 2:
                    is_rise = None  # marks wander: suppress the change
            if is_rise:
                kind = "sustained_rise"
                co = rise_onset(ts, ys, sig)
                if co is not None and co <= tau + 4.0:
                    tau = co
                else:
                    # fallback: SSE hockey stick (constant, then line)
                    bj = None
                    for jj in range(6, ns - 7):
                        val = ps.sse_const(0, jj) + ps.sse_line(jj, ns)
                        if bj is None or val < bj[0]:
                            bj = (val, jj)
                    if bj is not None:
                        tau_hs = (ts[bj[1] - 1] + ts[bj[1]]) / 2.0
                        if tau_hs <= tau + 4.0:
                            tau = tau_hs
            elif is_rise is not None:
                kind = "step_stable"
        if kind is not None:
            if pre_ok(tau) and post_ok(tau):
                change = (kind, tau)
            elif pre_ok(tau) and not post_ok(tau):
                post_all = [x for x in ta if x >= tau]
                if len(post_all) >= 2 and (ta[-1] - tau) < 14.0:
                    change = ("__unconf_tail__", tau)
    if change is not None:
        if change[0] == "__unconf_tail__":
            return ("insufficient_data", None)
        return change

    # Rule C: clear upward departure only at the very end
    cut = max(10, int(ns * 0.7))
    base = med(ys[:cut])
    delta_c = max(0.15, 3.0 * sig)
    last_base = -1
    for i in range(ns):
        if ys[i] <= base + delta_c:
            last_base = i
    if last_base >= 0:
        m = ns - 1 - last_base
        if 2 <= m <= 5:
            tail = ys[last_base + 1:]
            if med(tail) > base + delta_c and tail[-1] > base + delta_c * 0.7:
                t_pre = ts[last_base]
                t_first = ts[last_base + 1]
                s_val = ta[-1] - (t_pre + t_first) / 2.0
                if s_val < 7.0:
                    return ("insufficient_data", None)
    return ("no_change", None)

def classify(data):
    return solve(data["timestamps"], data["values"])

def main():
    import glob
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for in_path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        out_path = os.path.join(out_dir, os.path.basename(in_path)[:-3] + ".out")
        try:
            with open(in_path, encoding="utf-8") as f:
                data = json.load(f)
            label, tau = solve(data["timestamps"], data["values"])
            result = {"label": label, "onset_time": tau}
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")

if __name__ == "__main__":
    main()
