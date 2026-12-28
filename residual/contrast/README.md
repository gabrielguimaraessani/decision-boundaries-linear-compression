# Exact candidate sets in continuous boxes

A candidate is a class that can be a strict winner somewhere in the entire clipped pixel box. All input model weights are read as exact dyadic coefficients in the real teacher. The supplied data comprise the 478 nonconstant cases reported in the earlier experiment. The verification here also proves every excluded class loses strictly at every point in its box, so no label occurring only in a tie has been overlooked.

## Results

| Pixel radius | Two winners | Three | Four | Five | Cases |
|---|---:|---:|---:|---:|---:|
| 1/128 | 126 | 3 | 0 | 0 | 129 |
| 1/64 | 320 | 17 | 11 | 1 | 349 |
| Total | 446 | 20 | 11 | 1 | 478 |

Class count refers to the number of different winners attainable at different inputs. The five-class example is model base_3_64 on Digits image 1186 at radius 1/64. The possible winners are 0, 4, 7, 8 and 9. Therefore a single pair of class scores cannot handle every nonconstant box.

## Replay

The two mandatory scripts need Python 3.12, NumPy and the scikit-learn Digits images. Pass a directory containing the frozen arrays/ and cache/different_labels.csv. Use the same file order in that CSV as in the previous experiment. The first argument defaults to .. relative to this script. A second argument selects the output directory.

    python -B verify.py .. replay
    python -B graph.py .. replay
    for f in classes checks edges graph; do cmp "$f.csv" "replay/$f.csv"; done

In a disposable copy only, run python -B search.py .. to regenerate proposals.json. This optional optimizer uses SciPy 1.17, pandas and the earlier cache/guard.py. It maximizes the minimum score difference against all rivals by SLSQP. A positive candidate gives an input to test. A negative candidate supplies suggested multipliers for a convex mixture of rivals. Different proposals may require additional search. The checker never trusts optimizer convergence, floating score values or derivatives. Each key in proposals.json uses the zero-based witness row and target class joined by a dot. An array of length 64 gives input numerators and an array of length 10 gives class weights, both on a grid with denominator 2^24.

## Integer proof

The loaded hidden parameters W/2 and b/2, polynomial coefficients, and output weights and biases are converted to integers at scales 2^44, 2^38 and 2^37. Exact conversion is checked. Pixel coordinates have scale 2^26. After conversion, certificate inequalities use arbitrary precision integer arithmetic.

* For each included class the verifier checks a point inside the closed clipped box. It floors each rational activation to a grid of 2^-36 and charges one grid unit times the absolute output weights in both compared scores. The winning margin remains strictly positive.
* To exclude class c, it suffices to prove that a convex combination of rivals exceeds its score everywhere. A different rival may be responsible at different inputs. The verifier first tries each of the two given winners, then checks a proposed nonnegative mixture summing exactly to one with zero weight at c.
* On each preactivation interval, approximate the profile f by an arbitrary dyadic slope times the centered argument plus its residual. Floor f at equally spaced mesh points with exact rational division. Bound the residual between the minimum and maximum tabulated residuals with one upper rounding unit and a two-sided interpolation allowance. For half-width r, N cells and second derivative bound C, this allowance is C r²/(2N²). For zero width the function value alone suffices.
* For a numerator P over (1+t²)^m the next derivative numerator is (1+t²)P' − 2mtP. For each coefficient of degree j divide its magnitude by the integer floor of the square root of binomial(2m,j), sum, then round up. Retaining the jth term in the expansion of (1+t²)^(2m) proves this bound. The checker uses the recurrence for the second and third derivative bounds.
* Form the weighted sum of residual bounds, respecting signs. Combine linear terms before minimizing over the common input box. Its minimum equals its value at the center minus the sum of absolute gradient coefficients times half-widths.
* For an inconclusive mixture, enclose f' in the same manner using its second derivative f'''. Strictly signed partial derivatives place the minimum on the appropriate faces. Recompute on those faces. If needed, bisect a remaining coordinate and verify both closed halves. This induction proves a lower bound on the entire original box.
* File checks.csv records all 4,780 decisions. For a win, lower_e9 is a downward-rounded witness margin in units of 10^-9. For an exclusion it is a uniform lower bound on the rival mixture margin in the same units. The smallest reported margins are 0.000240107 and 0.000047741 respectively.

File classes.csv stores the exact masks with bit j denoting class j. The safe columns retain every class with an exclusion margin at most 0.2 as well. If each compiled score is within 0.1 of the real score, this enlarged set contains every compiled maximizer. Using it to reproduce a particular executable requires computing the retained original logits identically, including reduction order and the tie rule. The 0.1 assumption comes from the separate floating arithmetic budget, not from this integer proof. This extension only applies to these 478 boxes.

## Contrast graph and storage

Connect two labels when both can win somewhere in the same box. This graph captures co-occurrence, without implying adjacency on the decision boundary. There are 30 distinct unordered edges across all teachers and both radii. A graph with 10 vertices and h components, isolated vertices included, has incidence rank 10 − h. A spanning forest gives that many independent edge vectors. All edge vectors sum to zero on each component. The augmented output coefficient matrix has full column rank for each model, checked by a nonzero minor modulo 2^31 − 1. Thus this same incidence rank gives the exact dimension of the linear span of the requested output coefficient differences. This statement concerns linear recovery of all co-occurring contrasts. It gives no lower bound on arbitrary nonlinear class decisions.

In graph.csv, den=0 aggregates the two radii. Components are lists of digit labels separated by slashes. Basis vectors are differences from the smallest label in each component. The combined 20 output heads require 14,920 original scalar entries including biases. Omitting unused labels leaves 14,612 original coefficients. The contrast basis uses 13,120 real scalars, but 6,680 of those entries cannot be represented exactly as binary32. These are different storage strategies.

Charging one evaluation per box gives 341,280 output multiply-accumulates for ten full scores, 71,552 for exact selected scores and 75,296 for conservative selected scores. Directly materializing the differences to one reference per box reduces this to 37,424 in real arithmetic. A minimal stored spanning basis need not achieve that last cost because paths can require several differences. These counts exclude hidden evaluations, lookup, indexing and storage of mask metadata. They are arithmetic counts, not observed speedups.
