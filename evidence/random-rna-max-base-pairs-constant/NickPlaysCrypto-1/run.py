"""Lower bound for the Nussinov constant via banded complementary alignment."""
import json
from fractions import Fraction
from itertools import product
import numpy as np

WIDTH = 3
SCALE = 1 << 20
LETTERS = range(4)  # A, C, G, U
COMPATIBLE = ((0,0,0,1), (0,0,1,0), (0,1,0,1), (1,0,1,0))


def advance(state, x, y):
    row, col, xs, ys = state
    xs, ys = (x,) + xs, (y,) + ys
    new_row, new_col = [0] * (WIDTH+1), [0] * (WIDTH+1)
    for offset in range(WIDTH, 0, -1):
        # Entries are measured relative to the old diagonal score.
        i = offset-1
        new_row[offset] = max(row[i]+COMPATIBLE[x][ys[offset]], row[i-1] if i else 0)
        new_col[offset] = max(col[i]+COMPATIBLE[xs[offset]][y], col[i-1] if i else 0)
        if offset < WIDTH:
            new_row[offset] = max(new_row[offset], new_row[offset+1])
            new_col[offset] = max(new_col[offset], new_col[offset+1])
    gain = max(new_row[1], new_col[1], COMPATIBLE[x][y])
    assert gain in (0,1)
    row = tuple(v-gain for v in new_row[1:])
    col = tuple(v-gain for v in new_col[1:])
    return (row, col, xs[:WIDTH], ys[:WIDTH]), gain


def transition_table():
    # Start after padding both words with WIDTH copies of A. All initial
    # band cells have score zero. Only attainable states enter the table.
    zero = (0,) * WIDTH
    initial = (zero, zero, zero, zero)
    states = [initial]
    ids = {initial: 0}
    edges, rewards = [], []
    for state in states:
        following = []
        reward = 0
        for x, y in product(LETTERS, repeat=2):
            nxt, delta = advance(state, x, y)
            if nxt not in ids:
                ids[nxt] = len(states)
                states.append(nxt)
            following.append(ids[nxt])
            reward += delta
        edges.append(following)
        rewards.append(reward)
    return np.asarray(edges, dtype=np.int32), np.asarray(rewards, dtype=np.int64)


def enclosure():
    edges, rewards = transition_table()
    # Integer value iteration produces a candidate potential. Only the final
    # entrywise inequality is necessary for the bound. Over 80 iterations
    # the potential stays between 0 and 80*SCALE, safely inside int64.
    v = np.zeros(len(rewards), dtype=np.int64)
    for _ in range(80):
        v = (v[edges].sum(axis=1) + SCALE*rewards) // 16
    assert v.min() >= 0 and v.max() <= 80*SCALE
    surplus = v[edges].sum(axis=1) + SCALE*rewards - 16*v
    lower = Fraction(int(surplus.min()), 32*SCALE)
    print(f'{len(rewards)} reachable states; verified minimum surplus {int(surplus.min())}')
    return lower, Fraction(1,2)


if __name__ == '__main__':
    print(json.dumps({'interval':[str(x) for x in enclosure()]}))
