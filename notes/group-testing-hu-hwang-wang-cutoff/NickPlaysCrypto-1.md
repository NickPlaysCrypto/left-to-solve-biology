# Individual testing is minimax through the inclusive ratio 269/100

With exactly d positives among n items, 0 < d < n, identifying the positives takes n−1 tests in the worst case whenever 100n ≤ 269d. The 43/16 proof below supplies the starting certificate. The final section extends it to 269/100. The full Hu–Hwang–Wang conjecture extends to 3. Priority is unverified.

## Exact worst-case counts for five small instances

There are n samples and exactly d positives. A pooled test returns one bit indicating whether its pool contains any positive. Each successive pool may depend on previous answers. The goal is to identify all positive samples with the fewest tests in the worst case. [Left to Solve contract](https://lefttosolve.com/biology/p/group-testing-hu-hwang-wang-cutoff) · [Hu–Hwang–Wang conjecture and definitions](https://arxiv.org/pdf/2012.02630)

| Positives d | Samples n | Minimum worst-case tests |
|---:|---:|---:|
| 2 | 6 | 5 |
| 3 | 8 | 7 |
| 3 | 9 | 8 |
| 4 | 11 | 10 |
| 4 | 12 | 11 |

Save the first code block as `run.py` and run `python3 run.py` to replay all five minimax searches. Each row gives its elapsed time. The final interval is for (4,12). The contract lists all five as computational warm-ups. The general cutoff conjecture remains open.

## Verification

Each state tracks all d-subsets consistent with previous answers. The recursive predicate asks whether a decision tree of at most h further tests can identify the correct subset. A state with at most one hypothesis succeeds. If there are more than 2^h hypotheses it fails because each leaf identifies at most one. Otherwise the predicate tries the possible pools and succeeds exactly when both outcome branches can be solved at depth h−1. A constant-outcome test can be dropped. All counts and bit masks use exact integers.

Items in the same cell of the history partition occurred in precisely the same past pools. Permuting them preserves the entire hypothesis set, so every new pool is equivalent to a representative specified by how many items it takes from each cell. After either answer, splitting the cells by membership in that pool preserves the invariant. The implementation enumerates all possible counts independently in every cell. The cache only reuses an answer for identical inputs.

Each search rules out depth n−2. An explicit matching upper bound tests n−1 individual items and infers the status of the last from the known d. The larger instance takes around one second on the local Mac under CPython 3.12. A separate all-pools implementation tries all pools without symmetry pruning for every 2 ≤ n ≤ 7 and every 1 ≤ d < n. It checks that the optimized solver accepts the reference optimum and rejects one fewer test.

## Exact replay

Prepared using OpenAI Codex (GPT-6). The following Python 3.12 program uses only the standard library.

```python
"""Exhaustive decision-tree feasibility for noiseless adaptive group tests."""
from functools import lru_cache
from itertools import combinations, product
import json
from time import monotonic


def feasible(n, d, depth):
    hypotheses = [sum(1 << i for i in indices)
                  for indices in combinations(range(n), d)]
    all_candidates = (1 << len(hypotheses)) - 1
    universe = (1 << n) - 1
    # negative[test] has a bit for every hypothesis disjoint from the pool.
    negative = [all_candidates]
    for item in range(n):
        avoids = sum(1 << j for j, hypothesis in enumerate(hypotheses)
                     if not hypothesis & (1 << item))
        negative.extend([mask & avoids for mask in negative])

    @lru_cache(maxsize=65536)
    def prefixes(cell):
        options = [0]
        while cell:
            bit = cell & -cell
            options.append(options[-1] | bit)
            cell ^= bit
        return options

    @lru_cache(maxsize=100000)
    def fits(candidates, cells, remaining):
        count = candidates.bit_count()
        if count <= 1:
            return True
        if count > 1 << remaining:
            return False
        capacity = 1 << (remaining - 1)
        for pieces in product(*(prefixes(cell) for cell in cells)):
            pool = sum(pieces)
            no = candidates & negative[pool]
            no_count = no.bit_count()
            if not 0 < no_count < count or max(no_count, count - no_count) > capacity:
                continue
            yes = candidates ^ no
            # Items with identical test histories are interchangeable.
            next_cells = tuple(part for cell, chosen in zip(cells, pieces)
                               for part in (chosen, cell ^ chosen) if part)
            branches = (yes, no) if count - no_count >= no_count else (no, yes)
            if all(fits(branch, next_cells, remaining - 1) for branch in branches):
                return True
        return False

    outcome = fits(all_candidates, (universe,), depth)
    fits.cache_clear()
    return outcome


if __name__ == '__main__':
    for d, n in [(2, 6), (3, 8), (3, 9), (4, 11), (4, 12)]:
        start = monotonic()
        if feasible(n, d, n - 2):
            raise ValueError(f'Found a shallower decision tree for {(d,n)}')
        # The matching upper bound follows by testing n-1 single items.
        print(json.dumps(dict(d=d, n=n, minimum=n-1, seconds=round(monotonic()-start, 3))), flush=True)
    print(json.dumps(dict(interval=[str(n-1), str(n-1)])))
```

## Individual testing is optimal through 43/16

Suppose exactly d of n items are positive, with 0 < d < n. Each adaptive query tests any subset and returns whether it contains a positive. Write M(d,n) for the minimum worst-case number of queries needed to identify every positive. Whenever 16n ≤ 43d, we obtain M(d,n) = n−1. This includes M(25,67) = 66 and the boundary case M(16,43) = 42. The conjectured cutoff is 3. [Problem](https://lefttosolve.com/biology/p/group-testing-hu-hwang-wang-cutoff)

Testing n−1 items individually always suffices since the known count determines the last item. For d ≥ 193 the matching lower bound throughout this range is the theorem of Leu, Lin and Weng. The computation below supplies the remaining 31,176 integer pairs with 1 ≤ d ≤ 192. Riccio and Colbourn previously reported computing the all-d cutoff 251/95. Priority for the inclusive 43/16 result is unverified. [Leu, Lin and Weng](https://scholars.ncu.edu.tw/zh/publications/note-on-a-conjecture-for-group-testing/) · [Riccio and Colbourn, p. 673](https://doi.org/10.11650/twjm/1500407300)

### How the finite certificate works

1. A binary tree of height h can distinguish at most 2^h possibilities. After a first query of size k, there are C(n−k,d) possible positive sets on its negative branch and C(n,d)−C(n−k,d) on its positive branch. Minimize the larger branch over k to obtain an initial lower bound.
2. A singleton first query costs at least 1 + max(M(d,n−1), M(d−1,n−1)). For any larger first query, Lemma 2.7 of Leu gives a lower bound of 1 + M(d−1,n−1) on the remaining cost after a positive answer. Add the first query and take the minimum of the two bounds. A useless query can be discarded. Applying this inequality in increasing order of n propagates lower bounds to larger instances. [Leu, Lemma 2.7](https://doi.org/10.1017/S1446181108000175)
3. For each listed step, try every query through the specified number of levels. Negative tests remove their items. Each previous positive test must contain a positive among its remaining members. Inclusion–exclusion gives the exact number of compatible d-subsets. A test only needs one representative for each choice of how many items it takes from every class of items with identical previous memberships. For a fixed choice from all other classes, increasing the count from the last class can only decrease the negative-branch count and increase the positive-branch count. This justifies both shortcuts in the inner loop.
4. A positive test with just one available member forces that item to be positive. Give these forced statuses to the algorithm for free and discard the constraints they satisfy. Queries containing a fixed positive can be answered immediately. If r positives remain among s available items and all constraints are satisfied, the residual cost is at least the previously certified M(r,s) lower bound. Otherwise, restrict to the subfamily with a positive in the intersection of all remaining positive tests. If that intersection is a singleton, fixing it gives the lower bound M(r−1,s−1). If it has at least two items, Lemma 2.7 gives 1 + M(r−1,s−1). Every member of this subfamily is consistent with the history.
5. A branch is impossible at the given height if it exceeds the leaf capacity or a residual lower bound exceeds its remaining tests. All choices at a node must fail on at least one outcome to certify an obstruction. An unresolved branch is treated as potentially feasible. Each of the 197 listed steps is checked against the preceding table before any new bound is inserted. The last loop explicitly checks n−1 for every finite pair, including equality in 16n ≤ 43d.

Save the following block as `verify_boundary.py` and run `python3 verify_boundary.py`. It needs only the standard library. A separate implementation used labelled item masks and removed redundant positive constraints to generate and check the bounds. The full proof uses the Python certificate and the published results.

```python
"""Verify conditional lower bounds for adaptive noiseless group testing."""
from functools import lru_cache
from itertools import product
from math import comb


def hypotheses(n, d):
    return comb(n, d) if 0 <= d <= n else 0


def elementary():
    table = {}
    for n in range(2, 517):
        for d in range(1, min(n, 193)):
            total = comb(n, d)
            # The larger first branch is minimized where negative counts
            # cross half the total. Include empty and uninformative pools.
            best = total
            for size in range(n+1):
                negative = hypotheses(n-size, d)
                best = min(best, max(negative, total-negative))
                if 2*negative <= total:
                    break
            table[d,n] = 1+(best-1).bit_length()
    return table


def propagate(table, first=2):
    for n in range(first, 517):
        for d in range(1, min(n, 193)):
            a = table.get((d,n-1), 0)
            b = table.get((d-1,n-1), 0)
            table[d,n] = max(table[d,n], min(1+max(a,b), 2+b))


def rejects(table, d, n, height, depth):
    # cells[mask] is the number of available items belonging to exactly
    # those earlier positive queries. Items in negative queries are removed.
    @lru_cache(maxsize=10000)
    def count(cells):
        result = 0
        for missed in range(len(cells)):
            available = sum(size for mask,size in enumerate(cells) if not mask & missed)
            term = hypotheses(available, d)
            result += -term if missed.bit_count()%2 else term
        return result

    def conditional_lower(cells):
        nitems = sum(cells)
        nt = len(cells).bit_length()-1
        forced = set()
        # A positive query with only one available member forces that item.
        for j in range(nt):
            parts = [m for m,size in enumerate(cells) if size and m & (1<<j)]
            if len(parts)==1 and cells[parts[0]]==1:
                forced.add(parts[0])
        remaining = (1<<nt)-1
        for mask in forced:
            remaining &= ~mask
        need, free = d-len(forced), nitems-len(forced)
        if not 0 < need < free:
            return 0
        if not remaining:
            return table.get((need,free), 0)
        # Requiring a positive in the intersection restricts to a subfamily.
        common = sum(size for m,size in enumerate(cells)
                     if m not in forced and (m & remaining)==remaining)
        if common:
            return table.get((need-1,free-1), 0) + int(common>=2)
        return 0

    def impossible(cells, h, levels):
        total = count(cells)
        if total<=1:
            return False
        if total>1<<h or conditional_lower(cells)>h:
            return True
        if not levels or total<=1<<(h-levels):
            return False
        large = max(range(len(cells)), key=cells.__getitem__)
        rest = [i for i,x in enumerate(cells) if x and i!=large]
        cap = 1<<(h-1)
        for counts in product(*(range(cells[i]+1) for i in rest)):
            left = list(cells)
            for i,x in zip(rest,counts):
                left[i]-=x
            def avoiding(k):
                left[large]=cells[large]-k
                return count(tuple(left))
            lo, hi = 0, cells[large]
            while lo<hi:
                mid=(lo+hi)//2
                if avoiding(mid)>cap:
                    lo=mid+1
                else:
                    hi=mid
            for k in range(lo,cells[large]+1):
                no=avoiding(k)
                if total-no>cap:
                    break
                if no>cap or impossible(tuple(left),h-1,levels-1):
                    continue
                taken=tuple(a-b for a,b in zip(cells,left))
                if not impossible(tuple(left)+taken,h-1,levels-1):
                    return False
        return True
    return impossible((n,),height,depth)


# Each row lists d, n, excluded height, and prefix depth.
ANCHORS = [
    (7, 27, 20, 2), (8, 33, 24, 2), (9, 36, 27, 4), (10, 40, 30, 2),
    (11, 43, 33, 3), (11, 44, 33, 2), (12, 47, 36, 2), (13, 50, 39, 3),
    (13, 53, 40, 2), (14, 56, 43, 4), (14, 57, 43, 2), (15, 60, 46, 2),
    (16, 63, 49, 4), (16, 64, 49, 2), (17, 67, 52, 2), (17, 69, 53, 4),
    (19, 73, 58, 5), (20, 74, 60, 2), (21, 75, 62, 3), (22, 76, 64, 3),
    (23, 77, 66, 3), (18, 71, 55, 2), (18, 73, 56, 2), (19, 76, 59, 2),
    (20, 79, 62, 5), (21, 80, 64, 2), (22, 81, 66, 2), (23, 82, 68, 2),
    (24, 83, 70, 3), (25, 84, 72, 3), (26, 85, 74, 3), (19, 77, 59, 2),
    (20, 80, 62, 2), (21, 83, 65, 2), (22, 86, 68, 5), (22, 87, 68, 2),
    (22, 89, 69, 3), (24, 93, 74, 5), (23, 93, 72, 2), (24, 96, 75, 2),
    (25, 99, 78, 5), (25, 100, 78, 2), (26, 103, 81, 2), (27, 106, 84, 5),
    (27, 107, 84, 2), (26, 106, 82, 2), (25, 105, 80, 3), (24, 104, 78, 5),
    (19, 97, 66, 2), (27, 109, 85, 2), (28, 112, 88, 5), (28, 113, 88, 2),
    (27, 112, 86, 2), (26, 111, 84, 3), (23, 107, 77, 2), (29, 116, 91, 2),
    (30, 119, 94, 4), (31, 122, 97, 5), (32, 123, 99, 2), (33, 124, 101, 2),
    (34, 125, 103, 3), (35, 126, 105, 3), (36, 127, 107, 3), (37, 128, 109, 3),
    (30, 120, 94, 2), (31, 123, 97, 2), (31, 125, 98, 3), (33, 129, 103, 5),
    (34, 130, 105, 2), (35, 131, 107, 2), (36, 132, 109, 2), (37, 133, 111, 3),
    (38, 134, 113, 3), (39, 135, 115, 3), (40, 136, 117, 3), (32, 127, 100, 2),
    (32, 129, 101, 2), (33, 132, 104, 2), (34, 135, 107, 5), (34, 136, 107, 2),
    (35, 139, 110, 2), (36, 142, 113, 5), (36, 143, 113, 2), (35, 142, 111, 2),
    (34, 141, 109, 2), (33, 140, 107, 3), (36, 145, 114, 2), (37, 148, 117, 5),
    (37, 149, 117, 2), (36, 148, 115, 2), (35, 147, 113, 2), (34, 146, 111, 3),
    (31, 142, 104, 3), (38, 152, 120, 2), (39, 155, 123, 4), (40, 158, 126, 5),
    (41, 159, 128, 2), (42, 160, 130, 2), (43, 161, 132, 2), (44, 162, 134, 3),
    (45, 163, 136, 3), (46, 164, 138, 3), (47, 165, 140, 3), (39, 156, 123, 2),
    (40, 159, 126, 2), (40, 161, 127, 3), (42, 165, 132, 5), (41, 165, 130, 2),
    (42, 168, 133, 2), (43, 171, 136, 5), (43, 172, 136, 2), (44, 175, 139, 2),
    (44, 177, 140, 5), (45, 179, 142, 2), (44, 178, 140, 2), (43, 177, 138, 2),
    (42, 176, 136, 2), (41, 175, 134, 3), (38, 171, 127, 2), (35, 167, 120, 3),
    (45, 181, 143, 2), (46, 184, 146, 4), (47, 187, 149, 5), (48, 188, 151, 2),
    (49, 189, 153, 2), (50, 190, 155, 2), (51, 191, 157, 2), (52, 192, 159, 3),
    (53, 193, 161, 3), (54, 194, 163, 3), (55, 195, 165, 3), (46, 185, 146, 2),
    (47, 188, 149, 2), (48, 191, 152, 2), (49, 194, 155, 5), (49, 195, 155, 2),
    (49, 197, 156, 2), (50, 200, 159, 5), (50, 201, 159, 2), (51, 204, 162, 2),
    (52, 207, 165, 4), (52, 208, 165, 2), (53, 211, 168, 2), (53, 213, 169, 4),
    (55, 217, 174, 5), (54, 217, 172, 2), (55, 220, 175, 2), (56, 223, 178, 5),
    (56, 224, 178, 2), (57, 227, 181, 2), (57, 229, 182, 5), (58, 231, 184, 2),
    (58, 233, 185, 2), (59, 236, 188, 3), (59, 237, 188, 2), (60, 240, 191, 2),
    (61, 243, 194, 3), (62, 247, 197, 2), (62, 249, 198, 4), (63, 252, 201, 5),
    (63, 253, 201, 2), (64, 256, 204, 2), (65, 259, 207, 4), (65, 260, 207, 2),
    (66, 263, 210, 2), (66, 265, 211, 4), (67, 269, 214, 2), (68, 272, 217, 3),
    (69, 276, 220, 2), (70, 279, 223, 3), (71, 283, 226, 2), (71, 285, 227, 2),
    (72, 288, 230, 3), (73, 292, 233, 2), (74, 295, 236, 3), (75, 299, 239, 2),
    (75, 301, 240, 4), (76, 305, 243, 2), (77, 308, 246, 2), (79, 315, 252, 2),
    (80, 321, 256, 2), (81, 324, 259, 3), (82, 328, 262, 2), (83, 331, 265, 2),
    (84, 337, 269, 2), (86, 344, 275, 2), (88, 351, 281, 2), (90, 360, 288, 2),
    (92, 367, 294, 2), (93, 373, 298, 2), (29, 115, 91, 6), (32, 139, 105, 6),
    (27, 132, 93, 6), (38, 151, 120, 6), (45, 180, 143, 6), (27, 108, 85, 7),
    (36, 144, 114, 7),
]

def verify():
    table=elementary()
    propagate(table)
    for d,n,h,depth in ANCHORS:
        if table[d,n] <= h:
            if not rejects(table,d,n,h,depth):
                raise ValueError(f"Unverified step {(d,n,h,depth)}")
            table[d,n]=h+1
            propagate(table,n+1)
    checked=0
    for d in range(1,193):
        for n in range(d+1,43*d//16+1):
            if table[d,n]!=n-1:
                raise ValueError(f"Unverified case {(d,n,table[d,n])}")
            checked+=1
    print(f"Verified {checked} finite cases, including M(25,67) = {table[25,67]}.")
    print(f"Checked the inclusive 43/16 cutoff through d=192 using {len(ANCHORS)} listed steps.")

if __name__=="__main__":
    verify()
```

## Inclusive cutoff of 2.69

Write n(d) = floor(269d/100). For 1 ≤ d ≤ 229 the following script checks M(d,n)=n−1 for all 44,393 pairs d < n ≤ n(d). It replays the previous certificate and 42 additional decision-tree obstructions. The last one rules out height 104 with 33 positives among 131 items. Propagating that bound gives M(58,156)=155. The labelled-item search and the separate membership-count verifier both exclude that height.

For larger d, define W(d,n,q) = 4^q C(n−q,d−q). The finite Hu–Hwang–Wang inequality bounds M(d,n) below by the smaller of n−1 and 2q + ceil(log2 C(n−q,d−q)), for 0 < q ≤ d < n. Thus 4W(d,n,q) > 2^n suffices. The strict comparison accounts for the ceiling. [Theorem 1.1 in Riccio and Colbourn](https://doi.org/10.11650/twjm/1500407300)

For each integer d from 230 through 729, take n=n(d) and q=floor((4d−n)/3). All 500 strict comparisons pass with exact integers. The block (d,n,q)=(500,1345,218) separately satisfies W ≥ 2^1345. Vandermonde’s identity gives W(d+500,n+1345,q+218) ≥ W(d,n,q) W(500,1345,218). To see this, count just the choices taking d−q elements from the first block and 282 elements from the second. Since n(d+500)=n(d)+1345, the strict inequality persists on each of the 500 residue classes. Individual optimality at n(d) implies individual optimality for every smaller n>d by Lemma 2.3 of Leu. [Leu, Lemma 2.3](https://doi.org/10.1017/S1446181108000175)

Save the preceding 43/16 verifier as `verify_boundary.py`. Save the block below as `submit269.py` in the same folder and run `python3 submit269.py`. It checks both certificates and the large-d reduction. The full argument is computer-assisted.

```python
"""Run beside verify_boundary.py from the preceding proof."""
from math import comb
import verify_boundary as earlier


def endpoint(d):
    return 269*d//100


def weight(d,n,q):
    return 4**q*comb(n-q,d-q)


def close_table(table, first):
    for n in range(first,617):
        for d in range(1,min(n,230)):
            a=table.get((d,n-1),0)
            b=table.get((d-1,n-1),0)
            table[d,n]=max(table[d,n],min(1+max(a,b),2+b))


def verify():
    earlier.verify()
    if weight(500,1345,218)<2**1345:
        raise ValueError("Block check failed")
    for d in range(230,730):
        n=endpoint(d)
        q=(4*d-n)//3
        if not (0<q<=d and 4*weight(d,n,q)>2**n):
            raise ValueError(("tail",d))
    table={}
    for n in range(2,617):
        for d in range(1,min(n,230)):
            total=comb(n,d)
            best=total
            for k in range(1,n+1):
                no=comb(n-k,d)
                best=min(best,max(no,total-no))
                if 2*no<=total:
                    break
            table[d,n]=1+(best-1).bit_length()
    for d,n,h,_ in earlier.ANCHORS:
        table[d,n]=max(table[d,n],h+1)
    close_table(table,2)
    for d,n,h,depth in EXTRA:
        if table[d,n]<=h:
            if not earlier.rejects(table,d,n,h,depth):
                raise ValueError(("step",d,n,h,depth))
            table[d,n]=h+1
            close_table(table,n+1)
    return [(d,n,table[d,n]) for d in range(1,230)
            for n in range(d+1,endpoint(d)+1) if table[d,n]<n-1]

EXTRA = [
    (71, 282, 226, 4), (76, 304, 243, 4), (78, 311, 249, 3), (79, 317, 253, 4),
    (82, 327, 262, 4), (83, 333, 266, 4), (85, 340, 272, 3), (87, 347, 278, 3),
    (88, 353, 282, 3), (89, 356, 285, 3), (91, 363, 291, 3), (92, 369, 295, 3),
    (94, 376, 301, 3), (96, 383, 307, 3), (97, 389, 311, 3), (98, 392, 314, 3),
    (100, 399, 320, 3), (101, 405, 324, 3), (103, 412, 330, 3), (105, 421, 337, 3),
    (107, 428, 343, 3), (109, 435, 349, 3), (113, 451, 362, 3), (114, 457, 366, 3),
    (17, 66, 52, 5), (26, 102, 81, 7), (35, 138, 110, 7), (42, 167, 133, 7),
    (43, 173, 137, 7), (49, 196, 156, 7), (51, 203, 162, 7), (52, 209, 166, 6),
    (56, 225, 179, 7), (58, 232, 185, 6), (60, 239, 191, 5), (61, 245, 195, 6),
    (65, 261, 208, 6), (67, 268, 214, 6), (69, 275, 220, 5), (73, 291, 233, 5),
    (74, 297, 237, 5),
    (33, 131, 104, 8),
]

if __name__=="__main__":
    missing=verify()
    if missing:
        raise ValueError(missing)
    print("Verified the inclusive cutoff 269/100.")
```
