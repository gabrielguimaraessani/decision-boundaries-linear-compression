# Exact control family with unequal dimensions and scales

Let $u\in B^k$ and $v\in B^\ell$ vary independently in closed Euclidean unit balls, where $k,\ell\ge1$. Write the positive-minus-negative teacher gap as

$$
 g(u,v)=a\|u\|^2-b\|v\|^2+c,\qquad a,b>0 .
$$

The loss is zero for a correct decision and $|g|$ for a wrong one. A competitor uses one scalar affine function plus at most $m$ signed squares of arbitrary affine forms, followed by a fixed sign convention. No routing or piecewise tests are allowed. The minimax worst loss is

$$
R_m=\min\left(\{C\}
  \cup\{b/2:m\ge k\}
  \cup\{a/2:m\ge\ell\}
  \cup\{0:m\ge k+\ell\}\right),
\qquad C=\max(0,\min(c+a,b-c)).
$$

The conditional sets are empty when their condition fails. The formula allows either orientation of a score test. When either class never wins strictly, the constant rule is exact. Assume henceforth $c+a>0$ and $b-c>0$.

## Upper bounds

The better constant has risk C. With k positive squares the sign of $c+a\|u\|^2-b/2$ has risk at most $b/2$, because the ignored negative contribution ranges from 0 to $-b$. With $\ell$ negative squares the sign of $c-b\|v\|^2+a/2$ has risk at most $a/2$. Both groups give the exact teacher.

## Lower bounds

Orient the candidate to be positive for the first class. Decompose its quadratic part into $p$ positive and $q$ negative squares, $p+q\le m$. If $p<k$ then a unit vector in the u space is orthogonal to all positive projections. Restricting to that line with v held fixed makes the candidate concave. For $q<\ell$ a corresponding unit direction in the v space makes the candidate convex.

When both signs are deficient, at $v=0$ the first direction gives antipodal endpoints with positive teacher gap $c+a$. At $u=0$ the second gives a negative gap $c-b$. To achieve risk below C the candidate would have to classify the four endpoints correctly. Concavity and convexity would then force both labels at the origin. The fixed tie priority makes at least one of the opposite inequalities strict.

When $q<\ell$ alone, choose u to put $s=c+a\|u\|^2$ as close as possible to $b/2$ in $[c,c+a]$. The center of the v chord has positive gap s, while its antipodes have negative gap $s-b$. Convexity rules out all three correct labels. The resulting lower bound is

$$
 \max_{s\in[c,c+a]}\min(s,b-s)=\min(C,b/2).
$$

Exchanging u and v and reversing the two labels gives the other lower bound $\min(C,a/2)$. The cases exhaust every competitor and prove the formula.

## An asymmetric transition

For $k=2$, $\ell=5$, $a=1$, $b=3/2$ and $c=0$, the four values are $1,3/4,1/2,0$ starting at $m=0,2,5,7$ respectively. In particular the best allocation can change from entirely positive to entirely negative as the budget increases. Keeping the two positive directions when moving to five terms cannot reach $1/2$ under that allocation. These are exact worst losses of the control family, not empirical estimates for the digit classifiers.
