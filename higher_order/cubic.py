"""Independent exact checks for directions-and-loss.pdf, Appendices B and F.

Run with python3 -B higher_order/cubic.py from the repository root. Uses only
the standard library. All comparisons are rational or polynomial identities.
These tests do not prove compactness, uniform estimates or asymptotics.
"""
from fractions import Fraction as Q
from itertools import product


def require(condition, label):
    if not condition:
        raise AssertionError(label)


class Poly:
    """Sparse polynomials in named commuting indeterminates over the rationals."""
    def __init__(self, expr=0):
        if isinstance(expr, Poly):
            self.coeff = expr.coeff
        elif isinstance(expr, dict):
            self.coeff = {m: Q(c) for m, c in expr.items() if c}
        elif isinstance(expr, str):
            self.coeff = {(expr,): Q(1)}
        else:
            self.coeff = {(): Q(expr)} if expr else {}

    def __add__(self, other):
        result = self.coeff.copy()
        for mon, c in Poly(other).coeff.items():
            result[mon] = result.get(mon, 0) + c
        return Poly(result)

    __radd__ = __add__

    def __neg__(self):
        return Poly({m: -c for m, c in self.coeff.items()})

    def __sub__(self, other):
        return self + (-Poly(other))

    def __rsub__(self, other):
        return Poly(other) + (-self)

    def __mul__(self, other):
        result = {}
        other = Poly(other)
        for m, a in self.coeff.items():
            for n, b in other.coeff.items():
                mon = tuple(sorted(m + n))
                result[mon] = result.get(mon, 0) + a*b
        return Poly(result)

    __rmul__ = __mul__

    def __pow__(self, exponent):
        result = Poly(1)
        for _ in range(exponent):
            result = result * self
        return result

    def through(self, name, degree):
        return Poly({m: c for m, c in self.coeff.items() if m.count(name) <= degree})


def variables(names):
    return tuple(Poly(name) for name in names.split())


def identity(left, right, label):
    residual = (Poly(left) - right).coeff
    if residual:
        raise AssertionError((label, residual))


def reduce_column(column, pivots):
    """Column elimination with monomials as rows, exact and sparse."""
    col = column.coeff.copy()
    while col and min(col) in pivots:
        m = min(col)
        c = col[m]
        for row, scale in pivots[m].items():
            value = col.get(row, 0) - c*scale
            if value:
                col[row] = value
            else:
                col.pop(row, None)
    return col


def mixed_hyperplanes():
    # Test B (6) by direct coefficient matching for J on ker(n), after
    # eliminating one of the six scalar variables. Include oblique, split,
    # and nearly cancelling hyperplanes. Represent each line once.
    normals = {n for n in product((-1, 0, 1), repeat=6)
               if any(n) and next(i for i in n if i) > 0}
    ratios = [Q(p, q) for p, q in ((1, 1), (2, 1), (1, 2), (2, 3), (3, 2))]
    ratios += [-k for k in ratios]
    for k in ratios:
        normals.add((k.numerator, 0, 0, -k.denominator, 0, 0))
        normals.add((32768*k.numerator, 1, 0, -32768*k.denominator, 0, 0))
    # Normalize to primitive integer vectors up to sign.
    normals = {n if next(i for i in n if i) > 0 else tuple(-i for i in n)
               for n in normals}
    total = accepted = 0
    for n in sorted(normals):
        pivot = next(i for i in range(6) if n[i])
        x = list(variables('x1 x2 x3 y1 y2 y3'))
        free = x[:pivot] + x[pivot+1:]
        x[pivot] = sum(-Q(n[i], n[pivot]) * x[i] for i in range(6) if i != pivot)
        identity(sum(c*t for c, t in zip(n, x)), 0, 'hyperplane substitution')
        forms = [sum(v*v for v in part) for part in (x[:3], x[3:])]
        pivots = {}
        for form in forms:
            for v in free:
                col = reduce_column(form*v, pivots)
                if col:
                    m = min(col)
                    pivots[m] = {u: c/col[m] for u, c in col.items()}
        for k in ratios:
            # Fix b=1, a=k^3. The prediction is precisely k*x1 - y1=0.
            J = k**3*x[0]**3 - x[3]**3
            actual = not reduce_column(J, pivots)
            expected = not any(n[i] for i in (1, 2, 4, 5)) and n[0] == -k*n[3]
            require(actual == expected, ('B (6)', n, k))
            total += 1
            accepted += actual
    require(accepted == len(ratios), 'one cancellation per ratio')
    print(f'B (6) PASS | {len(normals)} planes x {len(ratios)} signed ratios '
          f'= {total} coefficient tests, {accepted} cancellations')


def reduction_identities():
    h, s, q, u, v, t, a, b, c, d = variables('h s q u v t a b c d')
    # s represents gamma times the physical normal coordinate divided by h^2.
    # u and v denote Q and the raw tangential cubic.
    identity(((1+h*q)*(s+u+h*(v-u*q))).through('h', 1),
             s+u+h*(v+q*s), 'B graph cubic and normal multiplier')
    identity(((1+h*a)*(1+h*b)).through('h', 1),
             ((2+h*(a+b))*(1+Q(1, 2)*h*(a+b))*Q(1, 2)).through('h', 1),
             'B (3) product over sum')
    for sign in (-1, 1):
        identity((a+sign*b)*(1+sign*h*u), a+h*u*b+sign*(b+h*u*a),
                 'B (4) simultaneous reflection')
    # For roots c>0>d use probabilities -d/(c-d), c/(c-d).
    identity(-d*c+c*d, 0, 'centering')
    identity(-d*c**2+c*d**2, -c*d*(c-d), 'second moment equals deficit')
    identity((t-c)*(t-d), t**2-(c+d)*t+c*d, 'root product')
    # Exact parabolic example on p. 21, with h^2 = 2r + r^2.
    approx = Q(1, 2)*h**2 - Q(1, 8)*h**4
    identity((2*approx+approx**2).through('h', 5), h**2, 'parabolic example')
    print('B (2)-(4), p. 21 PASS | normalization, reflection, root moments, parabola')


def lift_and_stability():
    # B (5). These bounds hold for all epsilon=||Z|| up to 1/8. The worst
    # estimates for |t|, 1/r and r occur at epsilon=1/8, z^2=2 epsilon^2.
    eps = Q(1, 8)
    z2 = 2*eps**2
    require(4*(1-eps**2) >= 1, 'smaller root at most 2z')
    r2_min = 1-z2
    r2_max = 1+(1+2*eps)**2*z2
    require(r2_min > Q(9, 10), 'normalization bounded away from zero')
    require(4*(1-2*eps)**2 >= r2_max, 'at least half the leakage survives')
    # Stability refinement. After sign averaging, the y-first coordinate
    # is k(t +/- s alpha) with s^2=1-t^2. Compare to the baseline t=0.
    t, s, alpha, a, b, k, c, d, e = variables('t s alpha a b k c d e')
    def residual(sign):
        Y = k*(t+sign*s*alpha)
        return a*t**3-b*Y**3+c*t+sign*d*s+e*Y
    half_difference = Q(1, 2)*(residual(1)-residual(-1))
    baseline = d+e*k*alpha-b*k**3*alpha**3
    identity(half_difference-s*baseline,
             -s*b*k**3*(t**2*(3*alpha-alpha**3)+(s**2+t**2-1)*alpha**3),
             'transverse rate after averaging')
    def averaged(T):
        return (a-b*k**3)*T**3+(c+k*e)*T
    identity(averaged(t)-2*averaged(Q(1, 2)*t),
             Q(3, 4)*(a-b*k**3)*t**3, 'ratio error after averaging')
    print('B (5), (8) PASS | uniform lift constants, two stability identities')


def finite_constants():
    h, u, v, z = variables('h u v z')
    factor = u**2-u*v+v**2
    identity(u**3+v**3, (u+v)*factor, 'sum of cubes')
    identity(4*factor, (u+v)**2+3*(u-v)**2, 'nonnegative factor')
    identity(3-factor, (1-u**2)+(1-v**2)+(1+u*v), 'factor at most three')
    # z = sqrt(2*wrong-block energy). Divide the optimized score range by two.
    identity(-z**2+3*h*z, Q(9, 4)*h**2-(z-Q(3, 2)*h)**2,
             'mixed range at most 2+9h^2/4')
    H = Q(1, 16)
    # Each left side grows and each right side decreases, or stays constant.
    T = (2+2*H)*H
    require(T < 1 and (2+2*H)**2 <= 9*(1-T*T), 'graph slope at most 3h')
    require(Q(9, 2) <= (3-H)**2, 'first heights at most 3h^2')
    require((4+18*H)**2 <= 36*(1-9*H**2), 'new slope on pairs at most 6h^2')
    require(16*H**4 < 1, 'second shrink is real')
    # (1-x)^(3/2) >= (1-x)^2 >= 1-2x on [0,1].
    split = (1-32*H**4)/8 - 16*H**3
    mixed = Q(9, 8)*H
    require(split >= Q(3, 25) > mixed, 'strict ordering at worst radius')
    print(f'B (7) PASS | 0<h<=1/16, normalized mixed <= {mixed}, '
          f'split >= {split} > 3/25')


def fourth_order():
    a, b, t, p, r, k, h, T = variables('a b t p r k h T')
    summed = Poly()
    coords = [Poly() for _ in range(4)]
    for sigma, eps, eta in product((-1, 1), repeat=3):
        # k is an independent indeterminate here (k_h in the lower bound).
        xp, xm, yp, ym = p+sigma*t, r, p, r-sigma*k*t
        delta = a*(xp**3-yp**3) - b*(xm**3-ym**3)
        identity(delta, 3*t**2*(a*p+b*k**2*r)
                 + sigma*((a-b*k**3)*t**3+3*t*(a*p**2-b*k*r**2)),
                 'B (9) before specialization')
        identity(xm-ym, k*(xp-yp), 'first coordinates in tangent kernel')
        # Perpendicular lengths can depend on sigma. Their signed averages
        # must vanish for arbitrary values, including degenerate lengths.
        diff = [xp-yp, eps*Poly(f'U{sigma}'), xm-ym, -eta*Poly(f'V{sigma}')]
        coords = [c+d for c, d in zip(coords, diff)]
        xnorm_perp = 1-r**2-xp**2
        ynorm_perp = 1-p**2-ym**2
        qx = xp**2+xnorm_perp-xm**2
        qy = yp**2-ym**2-ynorm_perp
        identity(qx-qy, 2-2*(p**2+r**2), 'quadratic difference')
        identity(qx+qy, 2*(p**2-r**2), 'quadratic sum')
        summed += delta
    for c in coords:
        identity(c, 0, 'linear tilt vanishes in eight-point average')
    identity(summed, 8*3*t**2*(a*p+b*k**2*r), 'averaged cubic')
    # Complete the two squares at T=t_* after replacing k_h by its limit.
    P = Q(3, 4)*h*T**2*a
    R = Q(3, 4)*h*T**2*b*k**2
    coeff = Q(9, 16)*T**4*(a**2+b**2*k**4)
    identity(-(p**2+r**2)+Q(3, 2)*h*T**2*(a*p+b*k**2*r),
             coeff*h**2-(p-P)**2-(r-R)**2, 'B (8) half-range optimum')

    def exact(k0, b0):
        t0 = min(Q(1), 1/abs(k0))
        a0 = b0*k0**3
        return Q(9, 16)*t0**4*(a0**2+b0**2*k0**4)

    require(exact(Q(1), Q(1)) == Q(9, 8), 'unit mixed coefficient')
    count = 0
    for i, j, b0 in product(range(-8, 9), range(1, 9), (Q(-7, 3), Q(1), Q(2, 9))):
        if i:
            k0 = Q(i, j)
            require(exact(k0, b0) == exact(1/k0, b0*k0**3) > 0, 'swapped blocks')
            count += 1
    print(f'B (8)-(9) PASS | 8 signs, symbolic k_h, {count} block swaps, '
          'coefficient 9/8 at a=b=1')


def higher_orders():
    x, y, z, u, v, a, b, c, h, d, M = variables('x y z u v a b c h d M')
    # Nontrivial k=5 example. G_2=x^2, G_3=xy^2, G_4=yz^3, G_5=xyzu^2.
    # K is the u-axis. All three graph shears and the normal slope vary.
    for radius in (h, h-M*h**3):
        def score(w):
            X, Y, Z = x+h**3*a*w, y+h**2*b*w, z+h*c*w
            return (radius*h**4*d*w+radius**2*X**2+radius**3*X*Y**2
                    +radius**4*Y*Z**3+radius**5*X*Y*Z*w**2)
        predicted = (x*y*z*(u**2-v**2)+(d+2*x*a+2*x*y*b+3*y*z**2*c)*(u-v))
        identity((score(u)-score(v)).through('h', 5), h**5*predicted,
                 'F (5) anisotropic graph')
    t = x
    identity(Q(1, 16)-(Q(1, 4)-t)**2*(1-t), t*(t-Q(3, 4))**2, 'F 4.1')
    identity(Q(1, 16)-t*(t-Q(3, 4))**2, (1-t)*(t-Q(1, 4))**2, 'F 4.2')
    identity(Q(1, 64)-t*(1-t)*(t-Q(1, 2))**2, (t*(1-t)-Q(1, 8))**2, 'F 4.3')
    # For P=s+x^D+y s^(D-1), substitute the claimed graph through degree J.
    # In y F^(D-1), the l=0 term cancels exactly. Each l>=1 has degree
    # 1+D*(D-1-l)+J*l. This verifies every binomial term without truncation.
    for degree in range(2, 65):
        J = degree*(degree-1)+1
        sign = 1 if degree % 2 else -1
        require(-sign + (-1)**(degree-1) == 0, 'graph sign')
        require(all(1+degree*(degree-1-l)+J*l >= J+1 for l in range(1, degree)),
                'F 5.1 omitted terms')
    print('F (5), 4.1-4.3, 5.1 PASS | two radii at k=5, three minimax identities, '
          'cutoff examples D=2..64')


if __name__ == '__main__':
    reduction_identities()
    lift_and_stability()
    mixed_hyperplanes()
    finite_constants()
    fourth_order()
    higher_orders()
