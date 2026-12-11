"""Compute the exact crossing number of an explicit binary tanglegram."""
from itertools import combinations, product
from math import comb
import json
import sys


def balanced(labels):
    if len(labels) == 1:
        return labels[0]
    mid = len(labels) // 2
    return balanced(labels[:mid]), balanced(labels[mid:])


def switch(p, k, q, t):
    """Choose the local diagonal using one of two orthogonal sign matrices."""
    if k > t:
        p, q, k, t = q, p, t, k
    if t >= (1 << k) - 1:
        # Enumerate all sign columns modulo overall negation.
        return 0 if p == 0 else (q >> (p-1)) & 1
    return (p & q).bit_count() % 2


def digital(n):
    m = n.bit_length() - 1
    if n != 1 << m or m < 1:
        raise ValueError("the size must be a power of two, at least two")
    right = [None] * n
    for x in range(n):
        q = 0
        for t in range(m):
            k = m - 1 - t
            p = x >> (m-k)
            sign_bit = switch(p, k, q, t)
            bit = ((x >> t) & 1) ^ sign_bit
            q = (q << 1) | bit
        if right[q] is not None:
            raise AssertionError("duplicate image")
        right[q] = x
    return right


def ancestry(tree):
    """For each ordered pair of distinct leaves, record its LCA and order sign."""
    pairs = {}

    def visit(node):
        if isinstance(node, int):
            return [node]
        left, right = (visit(child) for child in node)
        for i in left:
            for j in right:
                pairs[i, j] = (node, 1)
                pairs[j, i] = (node, -1)
        return left + right

    labels = visit(tree)
    assert len(set(labels)) == len(labels)
    return labels, pairs


def exact_crossings(left, right, n):
    labels, lp = ancestry(left)
    other, rp = ancestry(right)
    assert sorted(labels) == sorted(other) == list(range(n))
    # Matrix entries give agreements minus disagreements by pair of LCAs.
    weights = {}
    for i, j in combinations(labels, 2):
        row, a = lp[i, j]
        col, b = rp[i, j]
        weights[row, col] = weights.get((row, col), 0) + a*b

    # The signed sum decomposes over connected components of nonzero entries.
    adjacency = {}
    for (row, col), weight in weights.items():
        if weight:
            a, b = (0, row), (1, col)
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
    unseen = set(adjacency)
    best_agreement = 0
    while unseen:
        todo = [unseen.pop()]
        component = set(todo)
        while todo:
            new = adjacency[todo.pop()] & unseen
            unseen.difference_update(new)
            component.update(new)
            todo.extend(new)
        rows = [node for side, node in component if side == 0]
        cols = [node for side, node in component if side == 1]
        matrix = [[weights.get((r, c), 0) for c in cols] for r in rows]
        if len(rows) > len(cols):
            matrix = list(zip(*matrix))
        # Once the row signs are fixed, each column sign can be optimized
        # independently. Rows equal up to sign can attain an optimum aligned:
        # first fix the optimal columns, then choose their best row signs.
        grouped = {}
        for row in matrix:
            key = min(tuple(row), tuple(-v for v in row))
            grouped[key] = grouped.get(key, 0) + 1
        column_vectors = list(zip(*[[v*count for v in row]
                                    for row, count in grouped.items()]))
        best = 0
        for free in product((-1, 1), repeat=len(grouped)-1):
            signs = (1,) + free
            score = sum(abs(sum(s*v for s, v in zip(signs, col)))
                        for col in column_vectors)
            best = max(best, score)
        best_agreement += best
    difference = comb(n, 2) - best_agreement
    assert difference % 2 == 0
    return difference // 2


def newick(tree):
    if isinstance(tree, int):
        return str(tree)
    return '(' + ','.join(map(newick, tree)) + ')'


if __name__ == '__main__':
    size = int(sys.argv[1]) if len(sys.argv) == 2 else 64
    left, right = balanced(range(size)), balanced(digital(size))
    value = exact_crossings(left, right, size)
    print(json.dumps(dict(n=size, L=newick(left)+';', R=newick(right)+';',
                          matching=[[i, i] for i in range(size)])))
    print(json.dumps(dict(interval=[str(value), str(value)])))
