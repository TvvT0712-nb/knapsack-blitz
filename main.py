# 0/1 Knapsack Blitz: exact solver, Python 3.13 stdlib only.
#
# Reads one batch from $MAKEFUN_INPUT_DIR/<id>.in (default /input) and writes
# answers to $MAKEFUN_OUTPUT_DIR/<id>.out (default /output). Standard input is
# closed and standard output is not read.
#
# Per case the solver picks the cheapest exact method the case's bound allows:
#   * all usable items fit -> their total value (O(n))
#   * capacity DP  (n*W cells)   when n*W <= 2_000_000
#   * value DP     (n*TV cells)  when n*TV <= 2_000_000
#   * Pareto frontier of non-dominated (weight, value) pairs, with an abort
#     that falls back to a DP / meet-in-the-middle when the frontier grows
#   * meet-in-the-middle when n <= 30 and no DP is cheap
# Every answer is the exact optimum; nothing here is a heuristic.
import os
from bisect import bisect_right
from itertools import repeat
from operator import add

_CAP_CELLS = 2000000


def _cap_dp(ws, vs, w):
    # Exact DP over capacities. Loop form wins for small w (no slice setup
    # cost); comprehension form wins for large w (C-level element work).
    dp = [0] * (w + 1)
    if w <= 300:
        for wi, vi in zip(ws, vs):
            for c in range(w, wi - 1, -1):
                nv = dp[c - wi] + vi
                if nv > dp[c]:
                    dp[c] = nv
    else:
        for wi, vi in zip(ws, vs):
            dp[wi:] = [x if x >= y + vi else y + vi
                       for x, y in zip(dp[wi:], dp[:w + 1 - wi])]
    return dp[w]


def _val_dp(ws, vs, w, total_value):
    # Exact DP over values: dp[v] = least weight achieving value v.
    inf = 1 << 62
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    for wi, vi in zip(ws, vs):
        dp[vi:] = map(min, dp[vi:], map(add, dp[:total_value + 1 - vi],
                                        repeat(wi)))
    for val in range(total_value, -1, -1):
        if dp[val] <= w:
            return val
    return 0


def _pareto(ws, vs, w, abort):
    # Exact frontier of non-dominated (weight, value) pairs, built item by
    # item. Returns None as soon as the frontier passes `abort` pairs, so a
    # caller can fall back to a cheaper method instead of paying for a blowup.
    pairs = [(0, 0)]
    for wi, vi in zip(ws, vs):
        new = [(a + wi, b + vi) for a, b in pairs if a + wi <= w]
        merged = sorted(pairs + new)
        pr = []
        best = -1
        last_w = -1
        for ww, vv in merged:
            if vv > best:
                if ww == last_w:
                    pr[-1] = (ww, vv)
                else:
                    pr.append((ww, vv))
                best = vv
                last_w = ww
        pairs = pr
        if len(pairs) > abort:
            return None
    return pairs[-1][1]


def _mitm(ws, vs, w):
    # Exact meet-in-the-middle for n <= 30.
    n = len(ws)
    h = n // 2

    def enum(lo, hi):
        pairs = [(0, 0)]
        for k in range(lo, hi):
            wi = ws[k]
            vi = vs[k]
            pairs += [(a + wi, b + vi) for a, b in pairs if a + wi <= w]
        pairs.sort()
        pr = []
        best = -1
        for ww, vv in pairs:
            if vv > best:
                pr.append((ww, vv))
                best = vv
        return pr

    pa = enum(0, h)
    pb = enum(h, n)
    if len(pa) > len(pb):
        pa, pb = pb, pa
    aw = [ww for ww, _ in pa]
    best = 0
    for ww, vv in pb:
        i = bisect_right(aw, w - ww) - 1
        if i >= 0:
            tot = vv + pa[i][1]
            if tot > best:
                best = tot
    return best


def _reduce_same_weight(ws, vs, w):
    # Exact: for each weight, an optimum uses only the W//weight
    # highest-value items of that weight (swap any lower-value taken item
    # for a higher-value untaken one of the same weight). Drops the rest.
    pairs = sorted(zip(ws, vs))
    out_w = []
    out_v = []
    tv = 0
    i = 0
    m = len(pairs)
    while i < m:
        j = i
        wi = pairs[i][0]
        while j < m and pairs[j][0] == wi:
            j += 1
        keep = w // wi if wi else j - i
        take = pairs[i:j] if keep >= j - i else pairs[j - keep:j]
        for ww, vv in take:
            out_w.append(ww)
            out_v.append(vv)
            tv += vv
        i = j
    return out_w, out_v, tv


def _solve_case(ws, vs, w, total_weight, total_value):
    n = len(ws)
    if n == 0:
        return 0
    if total_weight <= w:
        return total_value
    if n > 500:
        ws, vs, total_value = _reduce_same_weight(ws, vs, w)
        n = len(ws)
    cap_cells = n * w
    val_cells = n * total_value
    cap_ok = cap_cells <= _CAP_CELLS
    val_ok = val_cells <= _CAP_CELLS
    if n <= 30:
        r = _pareto(ws, vs, w, 4000)
        if r is not None:
            return r
        # Pareto blew up: cheapest exact method left.
        best = None
        best_cost = None
        if cap_ok:
            best = 0
            best_cost = cap_cells
        if val_ok:
            c = val_cells * 9 // 5
            if best_cost is None or c < best_cost:
                best = 1
                best_cost = c
        mitm_cost = (1 << (n // 2)) * 33
        if best_cost is None or mitm_cost < best_cost:
            best = 2
        if best == 0:
            return _cap_dp(ws, vs, w)
        if best == 1:
            return _val_dp(ws, vs, w, total_value)
        return _mitm(ws, vs, w)
    if cap_ok and (not val_ok or cap_cells <= val_cells * 9 // 5):
        # Pareto only where its frontier stays small: W in [200, 1000].
        # Above that the frontier can grow to ~W and cost more than the DP.
        if 200 <= w <= 1000:
            r = _pareto(ws, vs, w, w // 4)
            if r is not None:
                return r
        return _cap_dp(ws, vs, w)
    if val_ok:
        return _val_dp(ws, vs, w, total_value)
    # No DP bound is met. The rules promise this never happens; never
    # allocate a table we cannot afford. Try the frontier with a wide
    # abort, then meet-in-the-middle for moderate n, then the frontier
    # without an abort as a last resort.
    r = _pareto(ws, vs, w, 200000)
    if r is not None:
        return r
    if n <= 40:
        return _mitm(ws, vs, w)
    return _pareto(ws, vs, w, 1 << 62)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    a = list(map(int, data.split()))
    i = 0
    t = a[0] if a else 0
    i = 1
    out = []
    for _ in range(t):
        n_in = a[i]
        w = a[i + 1]
        i += 2
        ws = []
        vs = []
        tw = 0
        tv = 0
        for _ in range(n_in):
            wi = a[i]
            vi = a[i + 1]
            i += 2
            if wi <= w and vi:
                ws.append(wi)
                vs.append(vi)
                tw += wi
                tv += vi
        out.append(str(_solve_case(ws, vs, w, tw, tv)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as f:
        f.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
