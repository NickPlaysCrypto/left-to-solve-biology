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
