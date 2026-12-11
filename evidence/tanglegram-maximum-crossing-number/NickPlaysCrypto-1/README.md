# A tanglegram with 64 leaves and minimum crossing number 948

A tanglegram draws two rooted binary trees facing one another and joins corresponding leaves. Flipping children at any internal node can remove crossings. For the matching below, every drawing still has at least 948 crossings and some drawing attains 948. Thus the maximum over 64-leaf tanglegrams is at least 948. The published construction gives 912 at this size. The family below also bounds the deficit from half the number of leaf pairs by a constant times the number of leaves for every power of two. The finite certificate and the general argument can be checked separately. [Left to Solve contract](https://lefttosolve.com/biology/p/tanglegram-maximum-crossing-number) · [Czabarka, Liu and Székely, journal Theorems 1 and 7](https://www.combinatorics.org/ojs/index.php/eljc/article/download/v31i1p57/pdf/)

## Replay

Run `python3 run.py` under Python 3.12. The first line gives two Newick trees and their matching, using the same integer label at each end of each edge. The last line gives the exact interval for the crossing number of this witness. The optional size argument selects a different power of two. The code uses integer arithmetic and the Python standard library. A separate development check used the level matrices below and explicit left-layout enumeration up to 16 leaves.

| Leaves | Exact minimum for this witness | Published construction |
|---:|---:|---:|
| 8 | 9 | 8 |
| 16 | 48 | 44 |
| 32 | 220 | 208 |
| 64 | 948 | 912 |
| 128 | 3934 | 3840 |
| 256 | 16040 | 15808 |
| 512 | 64816 | 64256 |

The published column uses Theorem 1, including at size 8 where the paper also gives a stronger example. Earlier public work obtained the same values 48 and 220 at sizes 16 and 32 by searching over matchings. [Pending submission 16](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/16)

## Construction

Write the leaves of each complete tree as binary strings of length m, with n = 2^m. A tree node is a prefix. Read prefixes as nonnegative integers, retaining their lengths. Use the following bit h(p,q), which depends on the two prefix lengths. Let u be the integer of the shorter prefix and v that of the longer, choosing p as the shorter index in a tie. Set a = 2^(shorter length) and b = 2^(longer length).

- If b ≥ 2^(a−1), set h to zero for u=0. For u>0 take bit u−1 of v, numbering from its least significant bit at zero.
- Otherwise let h be the parity of the bitwise AND of u and v.

For a left leaf x, generate its right partner y one bit at a time, writing x and y from most to least significant. At step t = 0,...,m−1, let k = m−1−t, p be the first k bits of x, and q the first t bits of y. Set

    y[t+1] = x[k+1] XOR h(p,q)            (positions start at 1).

Fix any first k bits of x and first m−k bits of y. Exactly one x realizes these prefixes. To recover it, use the last given y-bit to obtain x[k+1], then the preceding y-bit to obtain x[k+2], and continue until all of x is known. Every recovered bit satisfies its generating equation. Taking k = 0 proves bijectivity. Consequently a box specified by prefix lengths k,t with k+t ≤ m contains exactly 2^(m−k−t) matches, by partitioning it into boxes whose prefix lengths sum to m. A box with k+t ≥ m contains at most one.

## Counting crossings

Take a left node p at depth k and a right node q at depth t. Let a,b,c,d count the matches in the four child boxes (00,01,10,11). In the unflipped layout, ad−bc is the number of agreeing pairs minus the number of disagreeing pairs having precisely p and q as their lowest common ancestors. Flipping either node reverses its sign. Each pair contributes at just one pair of ancestors. If M is the matrix of these coefficients, the smallest crossing count is half of C(n,2) minus half of the maximum of uᵀMv over sign vectors u and v.

For k+t ≤ m−2, all four child boxes have equal counts. For k+t ≥ m there is at most one match in the parent box. Both ranges give zero coefficients. At k+t = m−1 the two matches occupy opposite corners, and their orientation is fixed by the defining equation. Thus M breaks into independent blocks B with entries (−1)^h(p,q), one for each pair of complementary depths. Signs in different blocks use disjoint nodes.

Set a = 2^min(k,t), b = 2^max(k,t). Put the shorter index first by transposing if necessary. In the parity case the block consists, up to column order, of b/a copies of the square order-a Walsh–Hadamard matrix. In the other case the columns run equally often over every length-a sign vector whose first entry is positive. In both cases the rows have squared length b and distinct rows have inner product zero. In the first case this follows by cancellation of a nontrivial binary character. In the second case, averaging an independent fair sign, or the product of two distinct such signs, gives zero. Hence BBᵀ = bI. For any sign vectors the Cauchy–Schwarz inequality gives |uᵀBv| ≤ b√a. This is ab/√a, where ab = n/2.

Define D(n) = C(n,2)/2 − γ(n), with γ the maximum minimum crossing count over all size-n tanglegrams. The explicit family therefore gives

    D(2^m) ≤ (n/4) Σ_{k=0}^{m−1} 2^(−min(k,m−1−k)/2)
           ≤ n/[2(1−1/√2)].

The second inequality bounds the sum by two geometric series. For powers of two n ≥ 2 the published upper bound on γ gives D(n) ≥ n/4. The singleton has D(1) = 0. The independent review also derives the lower bound directly by counting nodes whose two child subtrees both have odd size. Together these bounds establish linear order along powers of two. The argument leaves the asymptotic upper bound for D(n) at arbitrary sizes open. [Published universal bound](https://www.combinatorics.org/ojs/index.php/eljc/article/view/v31i1p57)

## Two checks of the finite witness

The main program generates the explicit trees and recomputes M from actual leaf pairs. It separates connected components of nonzero entries and maximizes the signed sum in each. After choosing row signs, the best column contribution is the sum of the absolute column sums. Identical rows up to sign can be aligned at an optimum by fixing optimum column signs and optimizing the rows. A global sign reversal lets one row sign be fixed. This calculation works for arbitrary labelled binary trees.

The second calculation uses the level formula. When all sign columns occur up to negation, the optimal signed sum is b times the mean absolute sum of a fair signs. Fix any row signs. Optimizing the column signs gives the sum of the absolute column sums, and this average is invariant under row flips because absolute value identifies opposite columns. For the parity blocks, the cross-check enumerates all row signs of the small square Walsh matrix and accounts for column repetitions. For 64 leaves the six block maxima are 32, 16, 12, 12, 16, 32. Their sum is 120. Thus (2016−120)/2 = 948. It checks agreement between the two methods for every power of two through 512 and also uses the site's direct layout method through 16 leaves.

## Independent review

A separate implementation received the two trees and matching as input. Its parity optimization produced an unconditional cost of 912 and a minimum additional cost of 36 across six components. It reconstructed the attaining layout and counted 948 inversions. A second agent audited the dyadic argument. Prepared using OpenAI Codex (GPT-6).
