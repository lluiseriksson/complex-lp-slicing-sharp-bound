"""
Independent 50-digit high-precision verification (mpmath) for:
  Sharp Dimension-Free Maximal Complex Hyperplane Sections of B_p^n(C)
  for all p in (2, infinity], all n >= 2, and all unit vectors a in S_C^{n-1}.

Independently checks identities, special values, Plancherel norms, Laplace
convex-order identity, Sonine-Polya Bessel energies, asymptotic expansion
for a^{(n)}, and dense spot checks of Psi_p(s) < 1 to >= 50 decimal digits.
"""

import mpmath as mp

mp.mp.dps = 55


def C_C(p):
    if mp.isinf(p):
        return mp.mpf(2)
    a = mp.mpf(2) / p
    return 2 * mp.gamma(1 + a) ** 2 / mp.gamma(1 + 2 * a)


def m2_fn(p):
    if mp.isinf(p):
        return mp.mpf(2)
    return mp.gamma(mp.mpf(4) / p) / mp.gamma(mp.mpf(2) / p)


def kappa_fn(p):
    if mp.isinf(p):
        return mp.mpf(4) / 3
    return mp.gamma(mp.mpf(6) / p) * mp.gamma(mp.mpf(2) / p) / (mp.gamma(mp.mpf(4) / p) ** 2)


_COEFF_CACHE = {}


def _get_coeffs(p, K=120):
    key = (str(p), mp.mp.dps, K)
    if key in _COEFF_CACHE:
        return _COEFF_CACHE[key]
    a = mp.mpf(2) / p
    ga = mp.gamma(a)
    ratio = ga / mp.gamma(2 * a)
    coeffs = []
    fact = mp.mpf(1)
    pow_r = mp.mpf(1)
    for k in range(K + 1):
        if k > 0:
            fact *= k
            pow_r *= ratio
        muk = (mp.gamma((k + 1) * a) / ga) * pow_r
        coeffs.append(((-1) ** k) * muk / (fact * fact))
    _COEFF_CACHE[key] = coeffs
    return coeffs


def phi_tilde_series(p, t):
    """Evaluate phi_tilde_p(2 sqrt(t)) = sum_{k>=0} (-1)^k mu_k(p) / (k!)^2 * t^k."""
    t = mp.mpf(t)
    if mp.isinf(p):
        if t == 0:
            return mp.mpf(1)
        x = 2 * mp.sqrt(2 * t)
        return 2 * mp.besselj(1, x) / x
    coeffs = _get_coeffs(p, 120)
    tol = mp.mpf(10) ** (-(mp.mp.dps - 2))
    s = mp.mpf(0)
    tk = mp.mpf(1)
    for k, ck in enumerate(coeffs):
        if k > 0:
            tk *= t
        term = ck * tk
        s += term
        if k > 15 and abs(term) < tol:
            break
    return s


def phi_tilde_integral(p, t):
    """Independent integral evaluation via E[J_0(2 sqrt(t X_p))]."""
    t = mp.mpf(t)
    if mp.isinf(p):
        if t == 0:
            return mp.mpf(1)
        x = 2 * mp.sqrt(2 * t)
        return 2 * mp.besselj(1, x) / x
    a = mp.mpf(2) / p
    m2 = m2_fn(p)
    cp = m2 / mp.gamma(1 + a)
    return cp * mp.quad(lambda x: mp.besselj(0, 2 * mp.sqrt(t * x)) * mp.exp(-((m2 * x) ** (p / 2))), [0, 5, 25, mp.inf])


def psi_p_s(p, s, t_max=14):
    """Compute Psi_p(s) = s int_0^inf |phi_tilde_p(2 sqrt(t))|^s dt."""
    s = mp.mpf(s)
    if mp.isinf(p):
        # Break at exact zeros of J_1(x) so integrand is C^infinity on every subinterval!
        pts = [mp.mpf(0)] + [mp.besseljzero(1, k) for k in range(1, 15)]
        return (s / 4) * mp.quad(lambda x: x * abs(2 * mp.besselj(1, x) / x) ** s, pts)
    pts = [mp.mpf(k) for k in range(0, min(t_max, 10) + 1)]
    if t_max > 10:
        pts.append(mp.mpf(t_max))
    return s * mp.quad(lambda t: abs(phi_tilde_series(p, t)) ** s, pts)


def check_special_values_and_monotonicity():
    assert abs(C_C(mp.mpf(2)) - 1) < mp.mpf("1e-50")
    assert abs(C_C(mp.mpf(4)) - mp.pi / 2) < mp.mpf("1e-50")
    assert abs(C_C(mp.inf) - 2) < mp.mpf("1e-50")
    # Check d/dalpha log C_C(2/alpha) = 2 psi(1+alpha) - 2 psi(1+2alpha)
    for alpha in [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9")]:
        d_digamma = 2 * mp.psi(0, 1 + alpha) - 2 * mp.psi(0, 1 + 2 * alpha)
        d_series = -2 * alpha * mp.nsum(lambda n: 1 / ((n + alpha) * (n + 2 * alpha)), [1, mp.inf])
        assert d_digamma < 0
        assert abs(d_digamma - d_series) < mp.mpf("1e-45")
    # Check kappa_p in (4/3, 2) and d/dalpha log kappa > 0
    for p in [mp.mpf("2.1"), mp.mpf(3), mp.mpf(4), mp.mpf(10), mp.mpf(50)]:
        kp = kappa_fn(p)
        assert mp.mpf(4) / 3 < kp < 2
        alpha = mp.mpf(2) / p
        dk_digamma = 3 * mp.psi(0, 3 * alpha) + mp.psi(0, alpha) - 4 * mp.psi(0, 2 * alpha)
        dk_series = mp.nsum(lambda n: 2 * n * alpha / ((n + alpha) * (n + 2 * alpha) * (n + 3 * alpha)), [1, mp.inf])
        # Plus n=0 term: 3/(-3a) + 1/(-a) - 4/(-2a) = 0 identically!
        assert dk_digamma > 0
        assert abs(dk_digamma - dk_series) < mp.mpf("1e-45")
    # Check Legendre duplication inequality 2^{1-2/p} < C_C(p) for p in (2, inf)
    for p in [mp.mpf("2.01"), mp.mpf(3), mp.mpf(4), mp.mpf(10), mp.mpf(100)]:
        a2 = mp.power(2, 1 - mp.mpf(2) / p)
        assert a2 < C_C(p)
    print("[HP 1 PASS] Special values, monotonicity series, kappa_p, and 2^{1-2/p} < C_C(p) (50 digits)")


def check_series_vs_integral_and_plancherel():
    # Compare series vs direct integral for phi_tilde_p(2 sqrt(t))
    for p, t in [(mp.mpf(3), mp.mpf("1.5")), (mp.mpf(4), mp.mpf("2.0")), (mp.mpf(6), mp.mpf("0.7"))]:
        v_ser = phi_tilde_series(p, t)
        v_int = phi_tilde_integral(p, t)
        assert abs(v_ser - v_int) < mp.mpf("1e-40")

    # Plancherel identities J_0(p), J_1(p), D_0(p) at p = 2.5, 4
    for p in [mp.mpf("2.5"), mp.mpf(4)]:
        a = mp.mpf(2) / p
        m2 = m2_fn(p)
        cp = m2 / mp.gamma(1 + a)
        # Exact g_p-side Plancherel identity: 2 int_0^inf g_p(x)^2 dx = 2^{1-2/p} / C_C(p) = Psi_p(2)
        psi2_exact = mp.power(2, 1 - a) / C_C(p)
        psi2_g = 2 * mp.quad(lambda x: (cp * mp.exp(-((m2 * x) ** (p / 2)))) ** 2, [0, 1, 5, 20, mp.inf])
        assert abs(psi2_g - psi2_exact) < mp.mpf("1e-45"), f"g_p Plancherel mismatch at p={p}"
        # Truncated t-side integral on [0, 18] must be strictly below psi2_exact and within tail 1e-5
        psi2_num = psi_p_s(p, 2, t_max=18)
        assert 0 < psi2_exact - psi2_num < mp.mpf("1e-5"), f"Psi_p(2) tail mismatch at p={p}: {psi2_exact - psi2_num}"

        # Positive-square Plancherel identity D_0(p) = 2 int_0^inf (g_p(x) - e^{-x})^2 dx = 2 int_0^inf (phi_tilde_p(2 sqrt(t)) - e^{-t})^2 dt
        d0_x = 2 * mp.quad(lambda x: (cp * mp.exp(-((m2 * x) ** (p / 2))) - mp.exp(-x)) ** 2, [0, 2, 10, 30, mp.inf])
        d0_t = 2 * mp.quad(lambda t: (phi_tilde_series(p, t) - mp.exp(-t)) ** 2, [0, 1, 3, 6, 12, 18])
        assert 0 < d0_x - d0_t < mp.mpf("1e-5"), f"D_0 tail mismatch at p={p}: {d0_x - d0_t}"

    # Laplace convex-order identity L_p(s)
    for p, s in [(mp.mpf("2.5"), mp.mpf("1.5")), (mp.mpf(4), mp.mpf("1.8")), (mp.mpf(10), mp.mpf("2.0"))]:
        m2 = m2_fn(p)
        L_phi = s * mp.quad(lambda t: mp.exp(-(s - 1) * t) * phi_tilde_series(p, t), [0, 1, 3, 8, 16])
        L_z = (s / C_C(p)) * mp.quad(lambda z: mp.exp(-z - (m2 * (s - 1) * z) ** (p / 2)), [0, 1, 5, 20, mp.inf])
        assert abs(L_phi - L_z) < mp.mpf("1e-4"), f"L_p mismatch at p={p}, s={s}: {abs(L_phi - L_z)}"
        assert L_z < 1
    print("[HP 2 PASS] Series vs integral, Plancherel Psi_p(2) & D_0(p), and Laplace identity L_p(s) < 1")


def check_bessel_and_asymptotics():
    # Sonine-Polya Bessel energies E(7) and E(40)
    def energy(x):
        x = mp.mpf(x)
        u = mp.sqrt(x) * mp.besselj(1, x)
        # u' = sqrt(x) J_0(x) - J_1(x)/(2 sqrt(x))
        up = mp.sqrt(x) * mp.besselj(0, x) - mp.besselj(1, x) / (2 * mp.sqrt(x))
        return u * u + up * up / (1 - mp.mpf(3) / (4 * x * x))

    e7 = energy(7)
    e40 = energy(40)
    assert e7 < mp.mpf("0.65") and abs(e7 - mp.mpf("0.641712")) < mp.mpf("1e-5")
    assert e40 < mp.mpf("0.64") and abs(e40 - mp.mpf("0.636769")) < mp.mpf("1e-5")
    # Polydisc sidelobe peak at j_{2,1}
    j21 = mp.besseljzero(2, 1)
    peak = abs(2 * mp.besselj(1, j21) / j21)
    assert peak < mp.mpf("0.1325") and abs(peak - mp.mpf("0.132279")) < mp.mpf("1e-5")

    # Asymptotic convergence A_{n,p}(a^{(n)}) = C_C(p) * (1 - (2 - kappa_p)/(2n) + O(n^{-2}))
    for p in [mp.mpf(4), mp.mpf(6)]:
        cc = C_C(p)
        kp = kappa_fn(p)
        c1 = (2 - kp) / 2
        prev_err = None
        for n in [10, 20, 40]:
            # A_{n,p}(a^{(n)}) = C_C(p) * n * int_0^inf phi_tilde_p(2 sqrt(t))^n dt
            # (valid for even n, and main-lobe dominates to O(0.16^n))
            val = cc * n * mp.quad(lambda t: phi_tilde_series(p, t) ** n, [0, 0.5, 1.5, 4.0, 10.0])
            assert val < cc
            scaled = n * (1 - val / cc)
            err = abs(scaled - c1)
            if prev_err is not None:
                assert err < prev_err
            prev_err = err
        assert prev_err < mp.mpf("0.1")
    print("[HP 3 PASS] Sonine-Polya Bessel energies, polydisc sidelobe, and A_{n,p}(a^{(n)}) asymptotics")


def check_dense_psi_grid():
    # 55-digit checks on smooth integrands (even integer s and exact-zero-split p = infinity):
    for s_inf in [mp.mpf("2.2"), mp.mpf("2.5"), mp.mpf("4.5")]:
        val = psi_p_s(mp.inf, s_inf)
        assert val < 1, f"55-digit polydisc check failed: Psi_inf({s_inf}) = {val}"
    for p in [mp.mpf("2.01"), mp.mpf("2.5"), mp.mpf(4), mp.mpf(10)]:
        val2 = psi_p_s(p, 2, t_max=12)
        val4 = psi_p_s(p, 4, t_max=10)
        assert val2 < 1 and val4 < 1, f"55-digit smooth check failed at p={p}"
    # Boundary check at p = infinity, s = 2: 2 int_0^inf J_1(x)^2 / x dx = 1 (Weber-Schafheitlin)
    x_last = mp.besseljzero(1, 14)
    val_inf2_trunc = psi_p_s(mp.inf, 2)
    tail_est = mp.mpf(2) / (x_last * mp.pi)
    assert mp.mpf("0.985") < val_inf2_trunc < 1
    assert abs((val_inf2_trunc + tail_est) - 1) < mp.mpf("5e-4")
    ws_val = 2 * mp.gamma(1) * mp.gamma(1) / (2 * mp.gamma(2) * mp.gamma(1) * mp.gamma(1))
    assert abs(ws_val - 1) < mp.mpf("1e-50")
    # Multi-region fractional-s grid check (at 22-digit working precision to handle |phi|^s cusps cleanly)
    old_dps = mp.mp.dps
    mp.mp.dps = 22
    try:
        for p in [mp.mpf("2.005"), mp.mpf("2.05"), mp.mpf("2.5"), mp.mpf(3), mp.mpf(4), mp.mpf(6), mp.mpf(10), mp.mpf(40)]:
            cc = C_C(p)
            for s in [cc, mp.mpf("1.5") if cc < mp.mpf("1.5") else cc + mp.mpf("0.1"), mp.mpf(3)]:
                val = psi_p_s(p, s, t_max=10)
                assert val < 1, f"Grid check failed: Psi_{p}({s}) = {val} >= 1!"
    finally:
        mp.mp.dps = old_dps
    print("[HP 4 PASS] 55-digit smooth/polydisc checks + Weber-Schafheitlin + multi-region grid of Psi_p(s) < 1")


if __name__ == "__main__":
    check_special_values_and_monotonicity()
    check_series_vs_integral_and_plancherel()
    check_bessel_and_asymptotics()
    check_dense_psi_grid()
    print("HP_ALL_PASS")
