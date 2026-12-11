# A lower bound for maximum pairing in uniform random RNA

For uniform independent bases, with AU, GC and GU pairs, no crossings, and at least three bases inside each pair, the asymptotic expected maximum number of pairs per base is at least 343357/1048576 (approximately 0.32745075). This exceeds the lower bound reported in PR 2. The upper endpoint 1/2 in this candidate follows because two bases are required per pair. [Problem](https://lefttosolve.com/biology/p/random-rna-max-base-pairs-constant) · [Prior lower bound](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/2)

## From two words to one RNA structure

Take independent uniform words X and Y of equal length m and an independent uniform three-base spacer Z. The concatenation X Z reverse(Y) is uniform of length 2m+3. Any list of pairs with increasing indices in X and increasing indices in Y, all compatible, gives a nested structure in the concatenation. It uses each position at most once and even the innermost pair encloses all of Z. Thus a certified lower bound on the number of compatible aligned pairs per step in the two-word problem yields half that bound on pairs per base in RNA as m increases.

## A finite dynamic program

Pad each word on the left with three A's. Use grid paths from (0,0) that stay within |i−j|≤3. Horizontal and vertical moves skip a base and score zero. A diagonal move scores 1 when the new bases are compatible and 0 otherwise. D(i,j) is the maximum score. Each path gives a valid alignment. Removing pairs that use a padded position loses at most six points, independent of m.

After t bases of each padded word, store the last three bases of each word, newest first, and the six differences D(t,t−k)−D(t,t) and D(t−k,t)−D(t,t) for k=1,2,3. At t=3 the padded words contain only A, so all six differences are zero. The new pair of bases is independent and uniform among 16 outcomes. Compute the new row and column from the outside of the band inward, taking the maximum over allowed predecessor cells and adding the corresponding move score. The new diagonal gives its gain g relative to the old diagonal. After subtracting g from the six new entries we have the successor state. This is precisely the grid path recurrence. Starting from the padded state, exhaustive expansion closes after 95,398 distinct states.

## Integer certificate

Let Q = 2^20. The program constructs a bounded integer potential v on these states by 80 rounded value iterations. For every state s it then independently evaluates the sum over all 16 outcomes of Q g + v(successor) − v(s). The minimum is 10,987,424. Thus the conditional expectation of g + (v(successor) − v(s))/Q is at least 10,987,424/(16Q) at every step. Summing in time cancels the intermediate potentials. Their endpoint difference is uniformly bounded, and dividing by m makes it vanish, as does the padding loss. Dividing by two for RNA length gives the reported lower bound. No convergence assumption or floating-point operation enters the certificate. Every potential is between 0 and 80Q and all the 16-term sums fit in signed 64-bit arithmetic.

Run `python3 run.py` with NumPy. The final JSON line gives the standalone claim. PR 64 separately proposes the upper bound 4231/10000. Combining the two gives width 62684691/655360000, below 0.1. Credit for that upper bound belongs to PR 64. Prepared with OpenAI Codex (GPT-6). [Upper-bound submission](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/64)
