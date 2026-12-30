# Optimal logical error at 48 bits per round

[Section S4](../../prl_supplement.pdf) compares two ways to allocate 48 bits per round on a distance-25 patch. Both layouts keep every shot over 25 rounds at 0.2% circuit noise.

To reproduce the bounds, run this command from the [main folder](../../README.md).

~~~bat
python -B reproduce.py --only width48
~~~

| Layout | Count in [result.json](reference/result.json) | Bound on optimal error |
| --- | --- | --- |
| A, 24 layers × 2 groups | 1,854 marked trials out of 131,072 | At least 1.31579% |
| B, 12 layers × 4 groups | 1,446 matching errors out of 131,072 | At most 1.19529% |

At 99.8% joint confidence, the lower bound for A exceeds the upper bound for B.

## Why the counts differ

**A uses a lower bound.** Matching failed on 2,340 shots. For each such shot a reversible Markov chain samples a [path of possible fault histories](reference/bridge_A_131072_65536_4825614093766.npz). The field `A.successes` counts the paths marked by the rule in S4. A shot decoded correctly by matching contributes zero. The fraction of marked trials therefore uses the full sample. Under the rounded model, the probability of a mark bounds the optimal error from below.

**B uses an upper bound.** Matching provides an achievable error rate, so the optimal error can only be equal or lower. The field `B.k` is the sum of the [failure flags](reference/testB.npy), one per shot.

[design.json](design.json) specifies the seeds, sample sizes and path length. [crosscheck.py](crosscheck.py) reconstructs both projected graphs, evaluates the marks and computes the binomial tails with integer arithmetic. The limits include the allowance for rounding each edge probability.
