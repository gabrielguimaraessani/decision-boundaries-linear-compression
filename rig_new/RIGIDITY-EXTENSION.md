# Local decision rigidity with arbitrary pole orders and contrast bias

Research result for independent mathematical review. The argument uses only the local class decision and a real open set. The previously used fourth-power denominators are a special case.

## The statement

Let a contrast of two classes be

$$
g(x)=d+\sum_{i=1}^n f_i(a_i^\top x+b_i),
\qquad f_i=Q_i/D_i.
$$

Each profile is nonconstant, real rational, reduced, strictly proper and has no real pole. Normalize each denominator to be monic. Set $t_i=a_i^\top x+b_i$, $M=\sum_i\deg D_i$ and $r=\min_i(\deg D_i-\deg Q_i)$. On an open ball both classes strictly dominate all other classes, and each wins strictly somewhere. An exact finite decision tree has fixed leaf labels and must agree at all unique winners. There is no requirement at a tie.

**Proposition 1.** Suppose $n\ge3$ and every subset of at most four teacher directions is independent. The cleared numerator

$$
P=d\prod_i D_i(t_i)+\sum_i Q_i(t_i)\prod_{k\ne i}D_k(t_k)
$$

is absolutely irreducible. Some nonzero test in every exact finite polynomial sign tree is divisible by $P$. The minimum possible maximum test degree is $M$ for $d\ne0$ and $M-r$ for $d=0$.

**Theorem 2.** Suppose $n\ge5$ and every five teacher directions are independent. Consider finite sign trees whose tests are constants plus sums of strictly proper, real rational functions of affine forms with no real poles. Any exact tree needs a test with at least $n$ distinct direction lines. If no test uses more than $n$ lines, a test is a nonzero constant multiple of $g$ as a rational identity. No assumption on $d$ is needed. Degrees, denominator factors and pole multiplicities may vary across all teacher and candidate profiles.

The second statement exchanges four-wise for five-wise independence to gain the broader profile class. The original theorem still applies under its own hypotheses. Direction lines count nonzero directions modulo proportionality after merging parallel terms. Neither statement bounds latency, bit complexity or arithmetic circuit size. The decision tree includes the routing tests themselves.

## 1. Irreducibility and degree

Work over the complex field. For a root $p$ of $D_i$, let $H_{ip}=\{t_i=p\}$. On $H_{ip}$ the restriction of $P$ is $Q_i(p)\prod_{k\ne i}D_k(t_k)$, a nonzero polynomial. Choose a generic point of the intersection of three such hyperplanes with distinct indices. Independence ensures that there are no further pole hyperplanes at this point. Take affine coordinates $u,v,w$ vanishing on these three hyperplanes and let their respective pole multiplicities be $a,b,c$. Give these three variables positive integer weights $L/a,L/b,L/c$, where $L$ is the least common multiple of $a,b,c$. Give the remaining local coordinates positive weights. The lowest weighted part of $P$ is

$$
\alpha v^b w^c+\beta u^a w^c+\gamma u^a v^b,\qquad \alpha\beta\gamma\ne0.
$$

Inverting variables in the Laurent ring gives, up to a monomial unit, the diagonal sum $\alpha u^a+\beta v^b+\gamma w^c$. It is irreducible by Eisenstein in $u$ at a simple irreducible factor of $\beta v^b+\gamma w^c$. This binomial is square-free since a repeated factor would divide both monomial partial derivatives. Neither polynomial has a variable factor, so localization and inversion give irreducibility in the ordinary polynomial ring as well. Adding unused coordinates preserves this conclusion.

Lowest weighted forms multiply. Thus exactly one irreducible factor of $P$, counted with multiplicity, vanishes at the selected triple point. Each entire pair intersection belongs to a factor because the coordinate ring of that affine intersection is a domain. The three pairs in each triple therefore share a single factor. All pairs are linked by triangles between distinct index groups, using an auxiliary index to connect two poles of the same group. Call the resulting common factor $A$.

Write $P=AB$. On each pole hyperplane $B$ restricts to a nonzero constant. Otherwise it has a factor among the other restricted pole forms and hence vanishes at an entire pair intersection. That contradicts uniqueness at a triple point. To rule out a nonconstant $B$, choose any $i$ and a direction $y$ annihilating $a_i$ and none of the other teacher directions. Substitute $x=z+s y$. The highest coefficient of $P$ in $s$ is a nonzero constant times

$$
dD_i(t_i(z))+Q_i(t_i(z)).
$$

This never vanishes on any pole hyperplane of index $i$. If $B$ had positive degree in $s$, its highest coefficient would vanish there because its restriction there is constant for every $s$. The product of leading coefficients makes this impossible. Hence $B$ is invariant in all such directions. They span $\ker a_i^\top$, so $B$ depends only on $t_i$. Applying this to two independent indices makes $B$ constant. This argument removes the degree-count restriction on pole multiplicities.

If $d\ne0$, the top degree is $M$. Otherwise along a generic ray $s x$ the leading term of the sum at infinity is $s^{-r}\sum c_i/(a_i^\top x)^r$, summing over the profiles with minimum decay and nonzero leading coefficients $c_i$. This rational sum is nonzero because it has a distinct pole hyperplane for each term. The degree is then $M-r$.

Delete zero tests and multiply the remaining test polynomials to get $T$. Translate a segment joining opposite strict winners by arbitrary small transverse displacements $z$. On every such segment a sign-changing zero of $P$ must be a zero of $T$, otherwise all tests locally have fixed signs. If $P$ did not divide $T$, Gauss's lemma would give coprimality in the line parameter over the field of rational functions of $z$. Clearing a Bézout identity yields a nonzero polynomial in $z$ vanishing on an open set, which is impossible. Hence $P$ divides a nonzero test. A test on the sign of $P$ attains the degree because each denominator is positive on the real line. This also applies to the cleared numerators of rational tests.

## 2. An incidence forced by the pole pairs

Fix a nonzero decisive rational test with cleared numerator divisible by $P$. Merge parallel directions and omit constant terms by incorporating them into its bias. Write

$$
h(x)=e+\sum_{v\in S} h_v(v^\top x),
$$

where $S$ contains $m$ distinct lines represented by nonzero real vectors. Each $h_v$ is nonconstant, reduced and strictly proper. A constant test cannot be decisive.

**Pair incidence.** Take $v\in S$ outside the plane $E=\operatorname{span}(a_i,a_j)$ for two distinct indices. At least two other candidate lines lie in $\operatorname{span}(v,E)$.

If $E$ itself contains at least two candidate lines this is immediate. Otherwise fix arbitrary complex roots $p$ of $D_i$ and $q$ of $D_j$. On the flat $t_i=p,t_j=q$ the cleared numerator of $h$ vanishes identically. At most one candidate argument is constant on this flat. If that argument is a pole of its profile, reduction makes the cleared numerator nonzero at a generic point of the flat, a contradiction. Hence the rational sum $h$ itself is identically zero there, away from the poles of the remaining variables.

Group the nonconstant restricted profiles according to proportionality of their restricted linear parts. Each group separately sums to zero. Indeed a pole of a group could not be canceled by a group with a nonparallel direction on the flat. A group without poles is a polynomial, hence zero by strict properness in its common argument. The group of $v$ cannot be a singleton. If its only other member were $w=\lambda v+\mu a_i+\nu a_j$, with $\lambda\ne0$, we would have

$$
h_v(t)+h_w\big(\lambda t+\mu(p-b_i)+\nu(q-b_j)\big)=0
$$

as an identity for every pair of roots. Each denominator has at least two distinct roots since it is real, nonconstant and has no real zero. Varying each root independently forces $\mu=\nu=0$, since a nonconstant rational function cannot have a nonzero period. This would identify the two lines. Thus the group of $v$ has at least two other members, proving the incidence.

## 3. Counting directions

Assume $m\le n$. Suppose some $v\in S$ lies in no teacher pair plane. Project the teacher lines into the quotient by $v$. They become distinct projective points. No four are collinear, since their original rank would then be at most three. Collinear triples are disjoint. Otherwise the union of the two triples would have at most five independent original columns and the intersection of their spans would put $v$ in the span of one or two teacher lines. Further, a nonteacher projected point cannot lie on the lines of two different triples. Those triples are disjoint, and two intersecting lines span at most three vector dimensions in the quotient. Their six original columns would span at most four dimensions, contrary to five-wise independence.

For each teacher pair the incidence lemma requires at least two other candidate lines projecting onto the projective line through that pair. A projected candidate at a teacher point belongs to $n-1$ such pairs, plus at most one more from its possible collinear triple. A nonteacher projected point belongs to at most $\lfloor n/2\rfloor$ pairs if it lies on no triple line, or at most $3+\lfloor(n-3)/2\rfloor$ otherwise. Indeed distinct lines through that point use disjoint subsets of teacher points. Both bounds are strictly below $n$ for $n\ge5$.

Thus $n(n-1)\le(m-1)n\le n(n-1)$. Equality requires all $n-1$ other candidates to project to teacher points in triples. At least one teacher point is missed. For $n\ge6$, at least $n-3$ other points form ordinary pairs with this missed point, meaning there is no third teacher on the pair line. Each of those other points needs at least two copies. But $2(n-3)>n-1$. At $n=5$ there is at most one triple, so the two points outside it have no copies and their pair is uncovered. This contradiction puts every candidate in a teacher pair plane.

Each candidate now has a unique minimal support of size one or two among teacher directions, by four-wise independence. Consider two cases.

* If no candidate has singleton support, fix a candidate $v$ supported on two teachers. In the quotient by $v$, the $n-2$ complementary teacher points have no collinear triple by five-wise independence. No other candidate projects to a complementary teacher point $a_j$. Indeed membership in $\operatorname{span}(v,a_j)$ would make it a singleton, parallel to $v$, or supported on at least three indices, since the union of the supports in that assertion contains at most five teachers. Each other candidate therefore covers at most $\lfloor(n-2)/2\rfloor$ complementary pairs. But $(n-1)\lfloor(n-2)/2\rfloor < (n-2)(n-3)$ for every $n\ge5$, and the right-hand side is required by the pair incidence.
* If $v$ has singleton support $i$, each remaining candidate projects in the quotient by $v$ to a point supported on a singleton or pair among the $n-1$ remaining teacher indices. Each singleton projection belongs to $n-2$ of their pairs, and each double projection belongs to one, by independence of sets of at most five teacher columns. The pair incidence requires $(n-1)(n-2)$ incidences. Thus $m=n$ and every remaining projection is a singleton. For each $j\ne i$ let $k_j$ count candidates projecting to $j$. Every two counts sum to at least two. Their total is $n-1$, so all are one. Write these candidates as $w_j=a_j+\lambda_j a_i$ after scaling. For any pair $j,k$ outside $i$, choose a further index $t$ outside $i,j,k$. Apply the incidence to $w_t$ and the pair $a_j,a_k$. The only possible companions in $\operatorname{span}(w_t,a_j,a_k)$ are $w_j,w_k$, by independence of the teacher directions indexed by $i,j,k,t$ and any fifth index. Moreover these two companions belong to the span only if $\lambda_j=\lambda_k=0$, since that span does not contain $a_i$. Both companions are required, so all $\lambda_j$ vanish.

The candidate lines are exactly the teacher lines.

## 4. Proportionality without dividing by the bias

Rescale and translate the candidate profiles to use the same arguments $t_i$ as the teacher. Fix a triple of indices and choose $y$ annihilating exactly their three directions, using four-wise independence and the fact that a finite union of proper linear subspaces cannot cover a vector space. In the substitution $x=z+s y$, the leading coefficient in $s$ of each cleared numerator is a nonzero constant times the three-term cleared numerator, with its own constant retained. This holds even at zero bias, since the selected original arguments are independent. The leading coefficient of the teacher polynomial divides that of the candidate.

Write the three independent arguments as $u,v,w$. Off all poles, $d+f_i(u)+f_j(v)+f_k(w)=0$ therefore implies $e+h_i(u)+h_j(v)+h_k(w)=0$. Choose a regular complex solution avoiding poles of all the profiles and zeros of the three original derivatives. This is possible by choosing the first two function values generically and imposing the third, because each nonconstant rational function on the projective line is onto and has only finitely many forbidden values. Locally $w$ is a holomorphic function of $u,v$. Differentiating gives

$$
 h_i'(u)/f_i'(u)=h_k'(w)/f_k'(w)=h_j'(v)/f_j'(v).
$$

The first and last functions have independent variables, hence are a common constant. Rational identity extends the proportionality, and strict properness removes all additive constants. The common constant is nonzero because no candidate profile is constant. Any two triples sharing an index have the same proportionality since that profile is nonconstant. Connectivity of the triples identifies a single constant $c$ even when $d=0$. Substitution gives $e=cd$. This proves Theorem 2.

## 5. Audit, limitations and an exact example

The prior fourth-power argument passed a mathematical audit under its stated assumptions. Setting $d=0$ changes that argument because the degree can decrease, the top-degree argument need not retain all teacher factors, and the equality proof used division by $d$. The new proof uses pole pairs and overlapping triples instead. The original fixed-power irreducibility proof used $2n>8$ to exclude a remainder. Section 1 here uses a transverse leading coefficient instead.

As an explicit zero-bias example, take six coordinate directions in $\mathbb R^6$ and $f_i(t)=(-1)^i/(1+t^2)^i$ for $1\le i\le6$. The contrast vanishes at the origin. Moving the first coordinate alone gives positive values, and moving the second alone gives negative values. The powers vary, $M=42$, $r=2$ and the sharp sign degree is 40. An exact finite rational sign tree requires six directions in a test, and at width six one test is proportional to the original contrast. The full-bias formula 42 would be false here.

The irreducibility claim does need a lower limit on the number of terms. For two independent directions, $1/(1+x^2)-1/(1+y^2)$ has numerator $y^2-x^2$. Two tests of linear forms suffice to decide its sign.

## 6. Data and verification

Run from this directory, replacing the input path by the tree containing the earlier frozen arrays.

    python -B verify.py ../residual replay.csv
    cmp replay.csv six.csv

The 20 original models have nonzero pairwise biases. They verify the direction hypothesis but do not provide a test of the zero-bias case. The zero-bias example above provides that case independently.

For a matrix $W$ of teacher columns the archive stores positive integer column scales and one integer linear functional per scaled column. Set $A=W\operatorname{diag}(s)$ and $B=H A$ for the stored functional rows $H$. Integer arithmetic after clearing a common dyadic denominator verifies $5\max_{j\ne i}|B_{ij}|<|B_{ii}|$ for every row. A dependence involving at most six columns of $A$ would have a coefficient of maximal absolute value at some index $i$. Applying row $H_i$ gives a strict contradiction by the triangle inequality. The scales do not affect independence. The largest upward-rounded ratio was $0.199048714039$.

Although Theorem 2 only requires five-wise independence, the stronger test was feasible. Thus 1,472 short witnesses imply independence for all 25,755,246,304 six-column subsets within the 20 models. The script also checks all 900 contrasts retain the teacher poles without cancellations. The LP script proposes the dual vectors and plays no part in their validation. The exact verifier needs only NumPy and the standard library. These are conventional mathematical proofs with reproducible finite checks. Independent review and an investigation of priority are still required.
