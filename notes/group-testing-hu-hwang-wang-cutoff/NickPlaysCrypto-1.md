# Exact worst-case test counts for five adaptive pooled-testing instances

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

## Uniform cutoff supplement

For exactly d positives among n samples, with 0 < d < n, every adaptive algorithm needs at least n−1 tests in the worst case whenever 25n < 67d. Testing n−1 singleton samples attains the bound. In particular the inclusive rational cutoff c = 8/3 exceeds the catalog's target of 21/8. The endpoint n/d = 67/25 and the full conjectured cutoff of 3 remain outside this result. This is a computer-assisted consequence of published theorems. Priority is unverified. [Problem](https://lefttosolve.com/biology/p/group-testing-hu-hwang-wang-cutoff)

### Proof and replay

For d ≥ 193, the theorem of Leu, Lin and Weng applies whenever 16n ≤ 43d. The strict 67/25 range lies inside it since 67·16 < 43·25. For 1 ≤ d ≤ 192 the standalone verifier checks all 31,028 integer pairs d < n with 25n < 67d. Here are the two lower bounds used in the finite calculation. [Leu, Lin and Weng, original result](https://scholars.ncu.edu.tw/zh/publications/note-on-a-conjecture-for-group-testing/) · [Leu 2008, pp. 562–563 and Lemma 2.7](https://doi.org/10.1017/S1446181108000175)

1. Write M(d,n) for the minimum worst-case test count. A singleton first test leaves M(d,n−1) or M(d−1,n−1) tests in the two branches. Both are possible for 0 < d < n. For a first pool of size at least two, Lemma 2.7 of Leu's paper bounds the remaining minimax cost *conditional on a positive answer* below by 1 + M(d−1,n−1). Adding the first test gives a lower bound of 2 + M(d−1,n−1) for this choice. Taking the minimum over the two types of first test therefore gives a valid lower bound. Empty and constant-answer tests can always be discarded. Cases with d=0 or d=n cost zero.
2. A decision tree with h tests remaining can distinguish at most 2^h consistent positive sets. Consider its first t levels. Every resulting branch must have at most 2^(h−t) consistent sets. Enumerate the possible first pools and check both outcomes, allowing subsequent pools to depend on previous answers. If every possible choice fails on at least one outcome, depth h is impossible. Feasibility of this relaxed leaf-count test makes no claim that the rest of a tree exists. Early-ending branches may be padded with constant tests.

The verifier uses ordinary binomial coefficients for the first split. With a history of tests, a negative answer removes the entire pool from the available items. For each prior positive answer at least one member of that pool must be in the positive set. Inclusion–exclusion counts the surviving d-subsets exactly. Permuting items with identical previous test memberships preserves this count and all future decisions. Enumerating every number of members to take from each such class thus represents every possible next query. Within one class the representative pools are nested, so their negative-answer counts can only decrease. Binary search skips only choices already too large on the negative branch, and the loop stops when the positive branch exceeds capacity.

Starting from elementary first-split capacities, the program propagates lower bounds through the two kinds of first test. When needed it uses depths two through eight of the relaxed leaf-count test. The optional cutoff on when to try this expensive step can only discard opportunities to improve a lower bound. Every reported finite case excludes a full tree of depth n−2. A separate implementation using counts of test-membership classes instead of labelled representatives independently excluded depth n−2 on all 31,028 cases in the stated range. Against full enumeration of all labelled pools on 2–7 samples, all 355 small comparisons agreed, including 138 infeasible prefixes.

The numerical target c > 21/8 is already covered by prior literature. Riccio and Colbourn explicitly report their all-d calculation for 251/95 in the closing discussion. The present finite certificate reaches beyond that quoted value and supplies replay code. Lean 4.33.1 separately checked the elementary leaf-count bound on actual finite-set decision trees, the resulting first-pool capacity inequalities, and the arithmetic that combines the finite and large-d results. The large-d theorem, Lemma 2.7, and the connection of the entire Python calculation to the minimax theorem remain outside that Lean verification. [Riccio and Colbourn, p. 673](https://doi.org/10.11650/twjm/1500407300)

Run `python3 verify_cutoff.py` for the standalone verifier. The verifier uses only the Python standard library.

```python
"""Standalone replay of the strict 67/25 cutoff, using actual labelled pool masks."""
from functools import lru_cache
from itertools import combinations, product
from math import comb


@lru_cache(maxsize=200000)
def choices(available, d):
    return comb(available, d) if available >= d else 0


def ceiling_log(number):
    return (number-1).bit_length()


def base_table():
    bounds = {}
    for n in range(2,517):
        for d in range(1,min(192,n-1)+1):
            total = choices(n,d)
            # Enumerate sizes until the positive branch dominates. All larger
            # sizes then have a larger or equal worst branch.
            best = total
            for k in range(1,n+1):
                neg = choices(n-k,d)
                pos = total-neg
                best = min(best,max(neg,pos))
                if pos>=neg:
                    break
            prev = bounds.get((d,n-1),0)
            fewer = bounds.get((d-1,n-1),0)
            bounds[d,n] = max(1+ceiling_log(best),min(1+max(prev,fewer),2+fewer))
    return bounds


def prefixes(mask):
    options = [0]
    while mask:
        low = mask & -mask
        options.append(options[-1]|low)
        mask ^= low
    return options


def balanced_prefix(n,d,depth,height):
    all_items = (1<<n)-1
    @lru_cache(maxsize=8192)
    def count(available, positive_tests):
        # Exclude configurations missing any prior positive pool.
        total = choices(available.bit_count(),d)
        for j in range(1,len(positive_tests)+1):
            for subset in combinations(positive_tests,j):
                rest = available
                for pool in subset:
                    rest &= ~pool
                term = choices(rest.bit_count(),d)
                total += term if j%2==0 else -term
        return total

    def possible(available, positive, remaining, h):
        total = count(available,positive)
        if total>1<<h:
            return False
        if remaining==0 or total<=1<<(h-remaining):
            return True
        limit=1<<(h-1)
        cells=[available] if available else []
        for pool in positive:
            cells=[part for old in cells for part in (old&pool,old&~pool) if part]
        cells.sort(key=int.bit_count)
        options=[prefixes(c) for c in cells]
        # Fix counts from all cells except the largest. Its nested choices
        # monotonically increase the number of positive answers.
        for pieces in product(*options[:-1]):
            initial=sum(pieces)
            largest=options[-1]
            lo,hi=0,len(largest)-1
            while lo<hi:
                mid=(lo+hi)//2
                if count(available & ~(initial|largest[mid]),positive)>limit:
                    lo=mid+1
                else:
                    hi=mid
            for last in largest[lo:]:
                pool=initial|last
                rest=available & ~pool
                no=count(rest,positive)
                if total-no>limit:
                    break
                if no>limit:
                    continue
                if possible(rest,positive,remaining-1,h-1) and possible(
                    available,positive+(pool,),remaining-1,h-1):
                    return True
        return False

    return possible(all_items,(),depth,height)


def run():
    base=base_table()
    @lru_cache(maxsize=None)
    def ruled_out(d,n,h):
        if base.get((d,n),0)>h:
            return True
        if not 0<d<n or h>=n-1:
            return False
        if ruled_out(d-1,n-1,h-2) and (ruled_out(d,n-1,h-1) or ruled_out(d-1,n-1,h-1)):
            return True
        if h>=2 and choices(n,d)>1<<(h-1):
            # Try cheap checks before deeper ones. Failure of any necessary
            # information-capacity condition eliminates the whole tree.
            for depth in range(2,min(h,8)+1):
                if not balanced_prefix(n,d,depth,h):
                    return True
        return False
    checked=0
    for d in range(1,193):
        for n in range(d+1,(67*d-1)//25+1):
            if not ruled_out(d,n,n-2):
                raise AssertionError((d,n))
            checked+=1
    print(f'Every one of {checked} finite cases with 25*n < 67*d excludes depth n-2.')
    assert checked==31028
    assert 67*16 < 43*25

if __name__=='__main__':
    run()
```
