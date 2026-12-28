# Two signed squares versus every semidefinite quadratic contrast

This separate experiment comes after the one-square lower certificates. Its strict conclusions concern 110 explicitly specified full-dimensional convex **subregions** of the original 446 binary boxes. They do not establish strict superiority on the corresponding entire boxes. The comparison is between scalar sign tests using real arithmetic. It does not prohibit a piecewise affine tree or separate quadratic scores that can have an indefinite difference.

## What the test decides

Fix a case with exactly two possible winning classes a and b, in increasing label order. Put f = F_b − F_a. Let y be the 64 normalized coordinates of the original clipped box, with −1 ≤ y_i ≤ 1. Return b if

    q(y) = t + g^T y + (F[0] y)^2 − (F[1] y)^2 > 0,

and a otherwise. Here F[0] and F[1] are rows of the stored projection matrix, unrelated to the notation for teacher scores. The parameters in terms.npz are exact dyadics on a grid of step 2^−24. The arrays for model m, denominator d and image i have prefix m_d_i followed by _F, _g and _t. There are 193 scalar coefficients in this explicit representation. No optimality claim is made about their bit length. The diagonal vectors and Gram data are for offline verification only.

## The comparison domain

Read P, the four rows of the corresponding lower witness in square_new/chords.npy, in the normalized coordinates above. Set

    Dρ = conv({P₀,P₁,P₂,P₃} ∪ [−ρ,ρ]^64),     0 < ρ ≤ 1.

This convex set contains both endpoints and the midpoint of each of the two witness chords. The endpoint equalities, the midpoint identities and the bound |P_ij| ≤ 1 are checked directly. The lower bound L from square_new thus applies on Dρ. One chord forces a strictly positive quadratic direction in a correct scalar contrast, and the other a strictly negative one. One signed square plus an arbitrary affine part cannot achieve regret below L. The same lower bound applies to any number of squares of just one sign. It also applies to affine and constant tests. The claim assumes a fixed sign convention at ties.

The set contains a full centered 64-dimensional box of linear scale ρ relative to the original box. This is not a statement about the fraction of the original volume. The guaranteed inner cube has relative volume ρ^64, which can be very small. At ρ=1 the comparison is on the whole original box. Only a lower certificate carries automatically from a smaller set to a larger one.

## Upper bound on Dρ

The exact activation mesh and divided-difference enclosure are the ones verified in the residual archive. For each hidden component j,

    f_j(z_j + u_j^T y) = f_j(z_j) + f'_j(z_j) u_j^T y + α_j(y) (u_j^T y)^2,
    lo_j ≤ α_j(y) ≤ hi_j.

Let T and G denote the relative intercept and gradient using the downward-rounded values of f_j and f'_j. Let v_j denote the difference in output weights. The central quadratic matrix M uses coefficients v_j (hi_j+lo_j)/2, and the radius matrix H uses |v_j| (hi_j−lo_j)/2. Both are sums of those coefficients times u_j u_j^T. Put R = F[0]^T F[0] − F[1]^T F[1]. For the two signs σ=±1 the residual σ(f−q) is bounded above by

    σ(T−t) + ||G−g||₁ + 90 / 2^38 + y^T Aσ y,
    Aσ = H + σ(M−R).

The floor allowance uses Σ|v_j| ≤ 72 and ||u_j||₁ ≤ 1/4. Since the sign rule only chooses a less preferred label when |f| ≤ |f−q|, the larger ordered upper bound also bounds the teacher-score loss everywhere on the prescribed domain.

For any symmetric matrix A take

    a = max_{i,j} P_i^T A P_j,     b = max_i ||P_i^T A||₁,
    c = sum_i d_i + sum_{i,j} |(A − diag(d) + L L^T)_ij|.

The entries of d are nonnegative. Subtracting ||L^T y||² proves that c bounds the quadratic on the unit cube. Write y=(1−s)p+sρz for 0≤s≤1, p a convex combination of the four endpoints, z in the unit cube. Expanding the quadratic and using the convex combination twice gives

    y^T A y ≤ a(1−s)^2 + 2ρb s(1−s) + ρ²c s².

If ρb ≤ max(a,ρ²c), the maximum of the right side is max(a,ρ²c). Otherwise it is a + (ρb−a)²/(2ρb−a−ρ²c). The minimum of this value and c remains valid. This is the step that uses all four endpoints rather than a single visible section or sampled boundary.

The numerical search in alg.py forms signed low-rank proposals from the extremal eigenvectors on the projected four-endpoint span, the chord-direction span, or the whole space. It is a heuristic. Exact.py does not rely on its optimality. It uses arbitrary-precision integers and rational arithmetic for the residual and all support bounds. Its Cholesky and diagonal proposals in gram.npz are checked by paying the entire exact Gram residual, with no assumption on the numerical solver. Matrix A has integer scale 2^180, the product of 2^104 from the two projected factors, 2^37 from output coefficients, 2^38 from the activation enclosure, and two for the half-sum. The verification checks each sign and rounds the larger upper bound up in units 10^−12.

## Results

Each row of exact.csv has U + 10^−5 < L. Its rho column is the largest passing radius on the 1/16 grid **for the stored rule and certificate**. The 110 rows are all successful entries in the saved proposal set. The absence of a row says nothing about optimality. The 446 binary cases yielded 57 strict subregions at radius 1/64 and 53 at radius 1/128. Among them, 42 contain an inner cube of at least half the original side in every dimension, 11 reach at least 5/8, one reaches 11/16, and none of these particular bounds yields separation at ρ=1. Each stored test uses precisely two signed square terms. For any target strictly between U and L, this term count is minimal among affine functions plus sums of signed squares followed by a binary sign.

| Model | Original radius | Center | ρ | Lower L | Upper U |
|---|---:|---:|---:|---:|---:|
| base_0_32 | 1/64 | 95 | 11/16 | 0.018974652458 | 0.017750869404 |
| base_0_32 | 1/64 | 1197 | 5/8 | 0.030963706981 | 0.029479700178 |
| base_0_32 | 1/128 | 1197 | 5/8 | 0.007772367813 | 0.006488899822 |

The subregions and formulas were chosen after examining the teacher geometry. There is no statistical generalization claim and no membership-check timing. The certificate concerns real sign tests with quantized parameters. The exact real-arithmetic comparison does not automatically cover a floating implementation of the decision rule.

## Independent local theorem

Let a binary contrast f be C³ near a regular interior crossing x*, so f(x*)=0 and its gradient is nonzero. Assume the Hessian restricted to the tangent hyperplane has a positive and a negative direction. Choose orthonormal tangent eigenvectors u,v with restricted Hessian values 2a and −2b, a,b>0. In coordinates along u,v and their orthogonal complement, use the full-dimensional anisotropic box

    x = x* + h(su + tv) + h² w,   |s|,|t|≤1,    ||w||∞≤C,

with C fixed and sufficiently large. A third-order Taylor allowance uniform on this box gives

    f(x)=∇f(x*)·(x−x*) + h² (a s² − b t²) + O(h³).

The displayed affine-plus-two-squares rule therefore has O(h³) regret. Let n be the unit gradient direction and γ=||∇f(x*)||₂. On the chord centered at x*−h²a n/(2γ) with endpoints displaced by ±hu, the center is negative and the endpoints positive to leading magnitude a h²/2. On the chord centered at x*+h²b n/(2γ) with endpoint displacements ±hv, the signs reverse to leading magnitude b h²/2. Choose C large enough to contain both chords. Every semidefinite quadratic sign rule must err at one of the six points, with loss at least min(a,b)h²/4 for all sufficiently small h. This proves strict local separation in a whole class of smooth problems. The finite certificates above do not assume or require this asymptotic theorem.

More generally, suppose the active tangent eigenspace has p positive and q negative eigenvalues. Give each active direction width h and the orthogonal complement width C h². Retain all p+q diagonal terms for the O(h³) upper bound. With fewer than p positive squares there is a unit vector in the positive space orthogonal to all positive projections of the candidate. The candidate restricted to this direction is concave. A chord along it with center shifted using the smallest positive eigenvalue gives the same obstruction uniformly over that unit sphere. The negative-direction argument forces at least q negative squares. Thus p+q terms with the matching inertia are necessary for o(h²) regret and sufficient for O(h³) on this family of neighborhoods. This statement is for scalar quadratic sign decisions, not arbitrary analytic circuits.

## Reproduction

First replay the exact univariate envelopes, candidate masks, and lower witness checks in the two source directories. From this directory, with those paths adjusted as needed, run

    OPENBLAS_NUM_THREADS=1 python -B exact.py ../residual ../square_new

This regenerates exact.csv and curve.csv from the supplied coefficients and Gram proposals. To redo the search in a disposable copy, run

    OPENBLAS_NUM_THREADS=1 python -B alg.py ../residual ../square_new --search
    OPENBLAS_NUM_THREADS=1 python -B exact.py ../residual ../square_new --search

The first command additionally writes approximate proposal diagnostics. The final authority for reported U values is the exact integer checker. Linear algebra variations can change the proposal set on a fresh search.
