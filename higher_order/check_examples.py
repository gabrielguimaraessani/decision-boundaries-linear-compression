"""Exact polynomial checks of the examples in BOUNDARY-JETS.md. No dependencies.

Run python -B check_examples.py. This verifies the examples only. The general
proof uses analysis and is not a consequence of finite symbolic checks.
"""
from fractions import Fraction as F

def add(*terms):
    out={}
    for term in terms:
        for mon,c in term.items():
            out[mon]=out.get(mon,0)+c
    return {m:c for m,c in out.items() if c}

def scale(c,a):
    return {m:c*v for m,v in a.items() if c*v}

def prod(*terms,cap=None):
    out={(0,0):1}
    for term in terms:
        new={}
        for (i,j),c in out.items():
            for (k,l),v in term.items():
                key=(i+k,j+l)
                if cap is None or sum(key)<=cap:
                    new[key]=new.get(key,0)+c*v
        out={m:c for m,c in new.items() if c}
    return out

def sq(term):
    return prod(term,term)

def shift(p,c):
    return add(p,{(0,0):c})

def main():
    assert __debug__, "Run with assertions enabled."
    t={(1,0):1}
    r=shift(scale(-1,t),1)
    # Mixed cubic, 1/16 - (1/4-t)^2(1-t) = t(t-3/4)^2.
    assert shift(scale(-1,prod(sq(shift(t,F(-1,4))),r)),F(1,16)) == prod(t,sq(shift(t,F(-3,4))))
    # Flat cubic, with t=x^2.
    # 1/16 - t(t-3/4)^2 = (1-t)(t-1/4)^2.
    assert shift(scale(-1,prod(t,sq(shift(t,F(-3,4))))),F(1,16)) == prod(r,sq(shift(t,F(-1,4))))
    # Quartic, with t=x^2.
    # 1/64 - t(1-t)(t-1/2)^2 = (t(1-t)-1/8)^2.
    assert shift(scale(-1,prod(t,r,sq(shift(t,F(-1,2))))),F(1,64)) == sq(shift(prod(t,r),F(-1,8)))
    print("Three exact polynomial identities verified.")
    # Solve F = x^D + (-1)^(D-1) y F^(D-1) in the truncated
    # bivariate power series ring. A fixed point is unique by degree.
    y={(0,1):1}
    for d in range(2,65):
        j=d*(d-1)+1
        xd={(d,0):1}
        def mapping(poly):
            return add(xd,scale((-1)**(d-1),prod(y,*([poly]*(d-1)),cap=j)))
        f=xd
        for _ in range(j+1):
            g=mapping(f)
            if g==f:break
            f=g
        assert f==mapping(f)
        assert f=={(d,0):1,(d*(d-1),1):(-1)**(d-1)}
    print("Sharp cutoff examples verified in exact bivariate arithmetic for D=2,...,64.")
if __name__=='__main__':
    main()
