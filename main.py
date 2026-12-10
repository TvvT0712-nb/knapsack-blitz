# 0/1 knapsack, fastest exact solver. Single file, stdlib only.
#
# Reads one batch from /input/<id>.in, writes one answer per case to
# /output/<id>.out. The grader runs this file alone: no sibling imports,
# no network, deterministic output, and it exits with os._exit once the
# answers are on disk so interpreter shutdown costs nothing.
#
# How a case is picked apart (every case meets at least one of the four
# bounds the rules promise):
#   * every usable item fits together        -> the value sum
#   * n * W small                             -> DP over capacities
#   * n * total value small                   -> DP over values
#   * n <= 30                                 -> meet in the middle
# Both DPs have a bit-parallel (SWAR) form that packs a whole DP row into
# one big integer and updates it with a handful of word operations; the
# packed form is used whenever the packed table fits a 4M-bit budget.
# Anything else falls back to a plain Pareto-frontier DP, which is exact
# but only ever reached when the rules' bounds do not hold.
import os
from bisect import bisect_right
from itertools import accumulate

LIMIT = 2000000       # n*W / n*TV bound from the rules
SWAR_BITS = 4000000   # packed-bit budget for one SWAR table


def _load():
    ind = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outd = os.environ.get('MAKEFUN_OUTPUT_DIR')
    if not outd:
        outd = ind[:-5] + 'output' if ind.endswith('input') else '/output'
    names = sorted(os.listdir(ind))
    raw = open(os.path.join(ind, names[0]), 'rb').read()
    return outd, names[0], raw


def main():
    outd, name, raw = _load()
    nums = list(map(int, raw.split()))
    if not nums:
        os.makedirs(outd, exist_ok=True)
        fd = os.open(os.path.join(outd, 'empty.out'),
                     os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.close(fd)
        os._exit(0)
    pos = 1
    t = nums[0]
    out = []
    for _ in range(t):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        out.append(str(_case(nums, pos, n, cap)))
        pos += 2 * n
    blob = ('\n'.join(out) + '\n').encode()
    oname = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    os.makedirs(outd, exist_ok=True)
    fd = os.open(os.path.join(outd, oname),
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, blob)
    os.close(fd)
    os._exit(0)


def _case(a, p, n, cap):
    # One case; a[p:p+2*n] holds the flat [w, v, w, v, ...] pairs.
    if n == 0 or cap == 0:
        return 0
    s = a[p:p + 2 * n]
    ws = s[0::2]
    vs = s[1::2]
    # Slice fast path: each item fits on its own, every value is positive,
    # and the lot fits together, so the answer is the plain value sum.
    # max/min/sum over slices run in C and skip the Python filter loop.
    if max(ws) <= cap and min(vs) > 0 and sum(ws) <= cap:
        return sum(vs)
    # Keep only items that can ever be taken: light enough, worth something.
    it = [(w, v) for w, v in zip(ws, vs) if w <= cap and v > 0]
    if not it:
        return 0
    tw = 0
    tv = 0
    for w, v in it:
        tw += w
        tv += v
    if tw <= cap:
        return tv
    # Small n with a small cap or a small total value: the dispatcher is
    # already cheap, so skip the core cut and go straight to it.
    if len(it) <= 30 and (cap <= 2000 or tv <= 2000):
        return _dispatch(it, cap, tv)
    it = _core_cut(it, cap)
    tv = 0
    for _, v in it:
        tv += v
    return _dispatch(it, cap, tv)


def _core_cut(items, cap):
    # Same-weight reduction, done by weight bucket. For a fixed weight w a
    # solution can hold at most cap // w items of that weight, and among
    # them only the highest-valued ones can ever be used (swap any taken
    # lower-valued one for an untaken higher-valued one of the same weight:
    # weight unchanged, value up). So keep the top cap // w per bucket.
    # Sorting one bucket at a time beats sorting the whole list, and a
    # bucket that already fits needs no sort at all.
    buckets = {}
    for w, v in items:
        b = buckets.get(w)
        if b is None:
            buckets[w] = [v]
        else:
            b.append(v)
    out = []
    for w, vals in buckets.items():
        keep = cap // w
        if keep >= len(vals):
            out.extend((w, v) for v in vals)
        elif keep == 1:
            out.append((w, max(vals)))
        else:
            vals.sort(reverse=True)
            out.extend((w, v) for v in vals[:keep])
    return out


def _dispatch(items, cap, tv):
    # Pick the cheapest exact method the case's bounds allow. Capacity DP
    # first, then value DP, then meet-in-the-middle for n <= 30, then the
    # Pareto frontier as a last resort that the rules say never happens.
    n = len(items)
    if n * cap <= LIMIT:
        return _cap_dp(items, cap, tv)
    if n * tv <= LIMIT:
        return _val_dp(items, cap, tv)
    if n <= 30:
        return _mitm(items, cap)
    return _pareto(items, cap)


def _pareto(items, cap):
    # Frontier of (weight, value) pairs no other pair beats. Both halves
    # stay sorted by weight, so merging is cheap, and a pair survives only
    # while its value beats every lighter pair's. Exact for any input.
    fr = [(0, 0)]
    for wi, vi in items:
        cand = [(w + wi, v + vi) for w, v in fr if w + wi <= cap]
        merged = sorted(fr + cand)
        nf = []
        best = -1
        for w, v in merged:
            if v > best:
                best = v
                nf.append((w, v))
        fr = nf
    return fr[-1][1]


def _mitm(items, cap):
    # Meet in the middle: each half's Pareto frontier, then binary-search
    # the best right partner for every left frontier pair.
    h = len(items) // 2
    left = _halves(items[:h], cap)
    right = _halves(items[h:], cap)
    rw = [w for w, _ in right]
    rv = [v for _, v in right]
    ans = 0
    for w, v in left:
        i = bisect_right(rw, cap - w) - 1
        if i >= 0:
            tot = v + rv[i]
            if tot > ans:
                ans = tot
    return ans


def _halves(part, cap):
    """Pareto frontier of one half, built incrementally.

    After each item the list is pruned to its nondominated pairs
    (sorted by weight, strictly increasing value).  The frontier
    stays small for random data, so this avoids enumerating all
    2**k subsets of the half.
    """
    fr = [(0, 0)]
    for wi, vi in part:
        cand = [(w + wi, v + vi) for w, v in fr if w + wi <= cap]
        merged = sorted(fr + cand)
        vs = [v for _, v in merged]
        rm = list(accumulate(vs, max))
        fr = [p for i, p in enumerate(merged) if p[1] > (rm[i - 1] if i else -1)]
    return fr


# ----------------------------------------------------------------------
# Capacity DP: dp[w] = best value with total weight at most w.
# ----------------------------------------------------------------------

def _cap_dp(items, cap, tv):
    vmax = 0
    for _, v in items:
        if v > vmax:
            vmax = v
    # Lane width: value bits wide enough for tv + vmax, plus one guard bit.
    bits = (tv + vmax).bit_length() + 1
    if (cap + 1) * bits <= SWAR_BITS:
        return _swar_cap(items, cap, bits)
    return _list_cap(items, cap)


def _swar_cap(items, cap, L):
    # One big integer holds the whole dp row: lane w stores dp[w] in
    # L-1 value bits with the top bit kept as a guard. Per item:
    #   shifted = dp moved up by wi lanes, plus vi in every lane
    #   (the low wi lanes cannot use this item, so they are cleared)
    #   then a lane-wise max of dp and shifted.
    # The lane-wise max uses the guard bit as a per-lane "greater or
    # equal" flag: (a | guard) - b leaves the guard set exactly where
    # a >= b, and the subtraction can never borrow across lanes here
    # because both operands' lanes stay below 2**(L-1).
    lanes = cap + 1
    ones = ((1 << (lanes * L)) - 1) // ((1 << L) - 1)
    guard = ones << (L - 1)
    top = (1 << (lanes * L)) - 1
    dp = 0
    for wi, vi in items:
        sh = wi * L
        s = (dp << sh) + vi * ones
        # Lanes above cap can never be used (shifts only move lanes up,
        # so they never feed back down); dropping them keeps the packed
        # integer at table size instead of growing by wi lanes per item.
        s &= top
        s &= -(1 << sh)
        g = ((dp | guard) - s) & guard
        m = g | (g - (g >> (L - 1)))
        dp = s ^ ((dp ^ s) & m)
    return (dp >> (cap * L)) & ((1 << (L - 1)) - 1)


def _list_cap(items, cap):
    # Plain row DP with list comprehensions; only reached when the packed
    # table would bust the bit budget.
    dp = [0] * (cap + 1)
    for wi, vi in items:
        dp[wi:] = [a if a >= b + vi else b + vi
                   for a, b in zip(dp[wi:], dp)]
    return dp[cap]


# ----------------------------------------------------------------------
# Value DP: dp[v] = lightest weight reaching total value v (INF if none).
# ----------------------------------------------------------------------

def _val_dp(items, cap, tv):
    wmax = 0
    for w, _ in items:
        if w > wmax:
            wmax = w
    # Lane width: wide enough that INF + any weight still fits inside a
    # lane, so the packed add can never spill into the guard bit.
    bits = (cap + 2 * wmax + 1).bit_length() + 1
    if (tv + 1) * bits <= SWAR_BITS:
        return _swar_val(items, cap, tv, bits, wmax)
    return _list_val(items, cap, tv)


def _swar_val(items, cap, tv, L, wmax):
    # Lanes hold min weights; INF is cap + wmax + 1, safely above every
    # weight a real lane can ever hold, so INF + a weight still fits in
    # the lane and never sets the guard bit. Per item the packed row is
    # shifted up by vi lanes (the low vi lanes start as INF), wi is added
    # to every lane, and a lane-wise min keeps the lighter of old/new.
    # The answer is the highest lane whose weight is at most cap, read
    # off the top set guard bit of the "good lane" mask.
    lanes = tv + 1
    ones = ((1 << (lanes * L)) - 1) // ((1 << L) - 1)
    guard = ones << (L - 1)
    top = (1 << (lanes * L)) - 1
    inf = cap + wmax + 1
    infall = inf * ones
    dp = infall & ~((1 << L) - 1)
    lowcache = {}
    for wi, vi in items:
        sh = vi * L
        low = lowcache.get(vi)
        if low is None:
            low = infall & ((1 << sh) - 1)
            lowcache[vi] = low
        s = (dp << sh) | low
        s = s + wi * ones
        # Lanes above tv can never be used; dropping them keeps the
        # packed integer at table size instead of growing per item.
        s &= top
        g = ((s | guard) - dp) & guard
        m = g | (g - (g >> (L - 1)))
        dp = s ^ ((dp ^ s) & m)
    d = ((dp | guard) - (cap + 1) * ones) & guard
    good = guard ^ d
    return (good.bit_length() - L) // L


def _list_val(items, cap, tv):
    # Plain value DP; only reached when the packed table would bust the
    # bit budget.
    INF = 10 ** 30
    dp = [INF] * (tv + 1)
    dp[0] = 0
    for wi, vi in items:
        if vi == 0:
            continue
        dp[vi:] = [a if a <= b + wi else b + wi
                   for a, b in zip(dp[vi:], dp)]
    for v in range(tv, -1, -1):
        if dp[v] <= cap:
            return v
    return 0


main()
