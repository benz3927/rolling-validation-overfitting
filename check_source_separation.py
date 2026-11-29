"""Exact noiseless example for the source-assumption revision.

X is uniform on [0,1], Y=f0=1, and the basis is trigonometric.
The intercept estimate is 1; every retained nonconstant coefficient has
mean 0 and variance 1/m. No coefficient cap is used.
This checks a worked example, not the asymptotic theorem itself.
"""
from fractions import Fraction


def ceil_rational_power(m, numerator, denominator):
    """Smallest integer k with k**denominator >= m**numerator; exact integers."""
    target = m ** numerator
    lo, hi = 0, 1
    while hi ** denominator < target:
        hi *= 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if mid ** denominator >= target:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    print('Noiseless model: Y=1; Var(epsilon|X)=0 everywhere.')
    print('beta=1/3, alpha=2/5; exact uncapped integer dimensions.')
    print('m         Jg    Jh    m^(1-alpha) E[r_h]   E[r_g]/E[r_h]')
    for m in (1000, 10000, 100000, 1000000, 100000000):
        jg = ceil_rational_power(m, 1, 3)
        jh = ceil_rational_power(m, 2, 5)
        rh = Fraction(jh - 1, m)
        rg = Fraction(jg - 1, m)
        scaled = float(rh) * m ** .6
        assert rh > rg >= 0
        # Since ceil(x)-1 lies in [x-1,x), the scaled risk tends to 1.
        assert 1 - m ** (-.4) - 1e-12 <= scaled <= 1 + 1e-12
        print(f'{m:<9} {jg:<5} {jh:<5} {scaled:<22.8f} {float(rg/rh):.8f}')
    assert ceil_rational_power(32768, 1, 5) == 8
    assert ceil_rational_power(100000, 2, 5) == 100
    print('PASS: original lower-risk scale can hold with zero noise variance.')


if __name__ == '__main__':
    main()
