# Lower certificates for the number and signs of squared projections

## Scope

The target is a vector of real-valued teacher logits F on one known continuous box. The loss at x is the largest teacher logit minus the teacher logit of the chosen class. The guarantee concerns the supremum of this loss on the box. Fix two classes a and b. A replacement chooses the largest of its scores with a fixed label priority at ties. We study the quadratic contrast

$$
 q(x)=\widehat F_a(x)-\widehat F_b(x)=\beta+\ell^\top x+x^\top A x,\qquad A=A^\top.
$$

The counts of positive and negative eigenvalues of A are its two inertia indices. Writing a quadratic with p positive and n negative signed squares and an arbitrary affine part forces these indices to be at most p and n, respectively. For instance, the common kernel of the positive directions has codimension at most p, and on it the quadratic part is nonpositive. Conversely the spectral decomposition attains the two inertia indices. A shift inside a square merely changes the affine part. These counts concern one contrast. Two class scores with one square each can have a difference with two squares. The obstruction does not apply to a tree with multiple comparisons and extra piecewise routing in the same box.

## Antipodal certificate

Suppose c has teacher winner b and every point $c+Hz$ with $\|z\|_2=1$ has teacher winner a, where H has k columns. The center and the entire surface must belong to the box. Assume every stated winner exceeds all rivals by at least $\delta>0$. Then any replacement with worst-case loss strictly below $\delta$ must have at least k positive eigenvalues in A.

Indeed the replacement has to match these labels. Every unit z gives

$$
 2z^\top H^\top A H z=q(c+Hz)+q(c-Hz)-2q(c)>0.
$$

If ties favor a, the center inequality is strict. If ties favor b, the surface inequalities are strict. Therefore $H^\top A H$ is positive definite. This also proves H has independent columns. An antipodal certificate with the winners exchanged forces at least k negative eigenvalues. Using both, with possibly different centers, proves that the smaller of their margins is a lower bound on regret for any contrast with either index below k. This includes multiclass boxes because the margin checks protect the asserted winner from all rivals.

A second application covers adaptive affine measurements. Suppose a deterministic policy sees the input only through scalar affine measurements chosen from previous answers. Follow its path at c. If the queried linear parts span fewer than k dimensions, some unit z makes Hz invisible to every one of them. The transcript and output coincide at c and c+Hz, forcing regret at least $\delta$ somewhere. A smaller uniform loss therefore requires at least k independent measurements at this particular center. This argument gives k rather than 2k, because the two opposed centers need not share a path.

## Sharp analytical controls

Let the domain be the product of two Euclidean unit balls of dimension k. The binary teacher has logit gap $g(u,v)=\|u\|^2-\|v\|^2$. Among rules with an arbitrary affine part and at most m signed squares, the minimax worst-case regret is exactly

| Number of squares | Best worst-case loss | Attaining rule |
|---|---:|---|
| $m<k$ | 1 | Any constant label |
| $k\le m<2k$ | 1/2 | Sign of $\|u\|^2-1/2$ |
| $m\ge2k$ | 0 | Sign of g |

For $m<k$, both indices are below k. The origin must receive one of the two labels. If it receives the negative label, the positive u unit sphere forces k positive eigenvalues for regret below one. If it receives the positive label, use the negative v sphere instead. The teacher tie at the origin causes no problem because its predicted label still fixes one comparison inequality. For $m<2k$, at least one index is below k. If positive directions are missing, fix v with squared norm 1/2 and use the u unit sphere about zero. If negative directions are missing, exchange u and v. This yields the lower bound 1/2. For the matching one-sided rule, a wrong positive has loss at most $1-\|u\|^2\le1/2$, and a wrong negative has loss at most $\|u\|^2\le1/2$. All constants in this example are exact.

For a two-dimensional control within the rational activation family, take $F_+(u,v)=(1+v^2)^{-4}$ and $F_-(u,v)=(1+u^2)^{-4}$ on $[-1,1]^2$. Its exact minimax losses are $15/16$ with affine scores only, $15/32$ with one signed square in the contrast, and zero with two. The same proof works by replacing squared radius with $1-(1+t^2)^{-4}$, whose range is $[0,15/16]$. For one square, test $u^2-s$ where $s=(32/17)^{1/4}-1$. For two, test $u^2-v^2$. This control has width two and zero contrast bias, outside the higher-width generic rigidity assumptions.

## Results on the archived networks

All 478 nonconstant model–box pairs have certified opposed witnesses for all three tested dimensions. Each row below summarizes the smaller of the two directional margins over the 478 cases.

| k | Forced signed squares below threshold | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|
| 1 | 2 | 0.000033572074 | 0.00684139 | 0.03096371 |
| 2 | 4 | 5.576502 × 10⁻¹² | 7.96991 × 10⁻⁵ | 0.000903883 |
| 10 | 20 | 3.2713 × 10⁻¹⁴ | 3.31951 × 10⁻⁶ | 3.85406 × 10⁻⁵ |

At k=1 there are 176 margins above 0.01 and 28 above 0.02. Model base_0_32 at radius 1/64 and image 1197 has classes 5 and 8. Every concave contrast for that ordered pair incurs at least 0.037026025511 regret. Every convex contrast incurs at least 0.030963706981. This lower bound rules out a single signed square at a smaller tolerance, including every semidefinite quadratic regardless of rank.

At k=2 there are 208 margins above 0.0001. At k=10 there are 344 margins above 0.000001 and 107 above 0.00001. Small positive thresholds primarily concern near-exact decisions. They have no direct implication at a regret tolerance of 0.1. Certificates are sufficient lower bounds, not the unknown optimal losses of actual boxes. The tables by themselves do not prove the sufficiency of any stated rank or strict superiority over lower ranks on these data. That requires matching upper certificates.

## Proof objects and replay

Run from this directory with Python assertions enabled. The source folder is the archived rational study containing arrays, center_fiber/check.py, midlower/chords.npy and results/crossings.csv. Replace ../residual if that folder was renamed. NumPy and scikit-learn are required. The image array is checked by checksum.

    python -B check.py ../residual --out replay
    python -B spheres.py ../residual --rank 2 --out replay
    python -B spheres.py ../residual --rank 10 --out replay
    for f in bounds spheres2 spheres10; do cmp "$f.csv" "replay/$f.csv"; done

The previous crossing file fixes the row order, box identity and class pair. At k=1, chords.npy gives four endpoints in units $2^{-38}$. Their separate midpoints are computed exactly. The first two points have winner a, with midpoint winner b. The last two have winner b, with midpoint winner a. The integer verifier evaluates all ten teacher scores using the source's exact dyadic evaluator, deducts twice its per-score allowance and floors every gap in units $10^{-12}$. File bounds.csv gives directional and minimum bounds. The columns concave_lower and convex_lower describe which form of the contrast is excluded.

For k=2 and k=10 the files spheres2.npy and spheres10.npy contain signed integers of shape (478,2,64,1+k) with common denominator $2^{56}$. The first column stores c and the others store H. Index zero forces positive inertia, index one forces negative inertia. Bounds in spheres2.csv and spheres10.csv use units $10^{-18}$. The following describes the verifier in spheres.py.

1. Check that row i of H has Euclidean norm at most the distance from coordinate i of c to the nearest box face, using squared integer comparisons. This proves whole-ball containment.
2. In sphere coordinates the j-th preactivation is $t_j+s_j^\top z$. The verifier bounds the displacement by $r_j\ge\|s_j\|_2$ using the integer square root plus one unit, at scale $2^{100}$. All weights and coefficients are read on checked dyadic grids.
3. Differentiate the profiles $P(t)/(1+t^2)^m$ three times by the numerator recurrence $(1+t^2)P'-2mtP$. For orders 0, 1 and 2 evaluate $f_j(t_j)$, $f'_j(t_j)$ and $f''_j(t_j)/2$ by integer division rounded down on the $2^{-80}$ grid. On the displacement interval, bound the absolute third derivative by evaluating the absolute numerator polynomial at $|t_j|+r_j$ and using the smallest denominator $(1+\max(0,|t_j|-r_j)^2)^7$. Call this bound $M_j$.
4. For any rival, let $w_j$ be the difference of the two output weights. Form a lower bound for the desired gap as a constant plus a linear term plus a quadratic form. Deduct $2^{-80}\sum |w_j|$ from the central value. For the linear term subtract the upper Euclidean norm of its gradient plus $2^{-80}\sum |w_j|r_j$. For the quadratic matrix use the sum of $s_js_j^\top$ times $w_j$ multiplied by the tabulated second-order coefficient, less $|w_j|(2^{-80}+M_jr_j/6)$ in each scalar coefficient. The last term follows from Taylor's remainder because $|s_j^\top z|^3\le r_j(s_j^\top z)^2$. The code rounds the pad upward.
5. On the unit sphere the quadratic contribution is at least the smallest diagonal entry minus its own absolute off-diagonal row sum, minimized row by row, by the inequality $2|z_i z_j|\le z_i^2+z_j^2$. The verifier compares the center and whole surface against all rivals. Positive lower bounds use only arbitrary-precision integer arithmetic after the exact dyadic conversions. No sampling of the surface or trust in numerical eigenvectors is needed.

For optional fresh searches in a separate folder, run the following. The linear programs in the chord search need SciPy. The sphere search uses the archived chords as starting proposals. It locates an interior crossing, selects tangent Hessian directions, scales the trial ellipsoid and translates its center. All candidates remain subject to the independent integer checks. Solver outputs can vary with the numerical environment.

    python -B find.py ../residual --out proposals
    python -B check.py ../residual --chords proposals/chords.npy --out proposals
    python -B spheres.py ../residual --rank 2 --search --out proposals
    python -B spheres.py ../residual --rank 10 --search --out proposals
