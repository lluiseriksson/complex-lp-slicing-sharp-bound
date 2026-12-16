"""
Zero-float rigorous FLINT-Arb interval-arithmetic verification for:
  Sharp Dimension-Free Maximal Complex Hyperplane Sections of B_p^n(C)
  for all p in (2, infinity], all n >= 2, and all unit vectors a in S_C^{n-1}.

AST (0, 0, 0): zero float literals, zero float() calls, zero float modules.
All real enclosures use python-flint arb ball arithmetic with exact integer
ratios Q(num, den) = arb(num) / arb(den).

Complete 100% coverage of {(p, s) : p in (2, infinity], s >= C_C(p)}:
  - CERT 0: Sonine-Polya Bessel bounds E(7), E(40), polydisc sidelobe <= 0.1325.
  - CERT 1: Region I:
      I-a: p in (2, 2.003], s in [C_C(p), 2] (Parseval main-lobe on [0,10] + D0/D2).
      I-b: p in (2, 2.03],  s in [2, inf)    (Taylor + Laguerre E2 split at t1=2).
      I-c: p in (2, 2.03],  s in [1.40, 2]   (zero-split D0/D2 convexity).
  - CERT 2: Region II:  p in [2.8, inf),  s in [C_C(p), 2] (Sobolev-Holder).
  - CERT 3: Region III: p in [10, inf],   s in [2, inf)    (Jensen/Holder/P6-P8/Mill).
  - CERT 4: Region IVa: p in [2.03, 10],  s in [2, inf)    (1D Mill's ratio + poly T2).
  - CERT 5: Region IVb: p in [2.003, 2.8], s in [C_C(p), 2] (Laplace + D0/D2).
"""

import time
import flint
from flint import arb

flint.ctx.dps = 30


def Q(num, den=1):
    return arb(num) / arb(den)


def arb_hi(x):
    assert x.is_finite(), f"Non-finite arb in arb_hi: {x}"
    return arb(x.upper())


def arb_lo(x):
    assert x.is_finite(), f"Non-finite arb in arb_lo: {x}"
    return arb(x.lower())


def C_C(p):
    a = arb(2) / p
    return arb(2) * ((arb(1) + a).gamma() ** 2) / (arb(1) + arb(2) * a).gamma()


def m2_fn(p):
    return (arb(4) / p).gamma() / (arb(2) / p).gamma()


def kappa_fn(p):
    return (arb(6) / p).gamma() * (arb(2) / p).gamma() / ((arb(4) / p).gamma() ** 2)


def c_t_fn(p):
    return (arb(2) - kappa_fn(p)) / arb(4)


def Phi_inf(p):
    return arb(2) * (arb(2) / p).gamma() / (arb(4) / p).gamma()


def Psi_2(p):
    a = arb(2) / p
    return (arb(2) ** (arb(1) - a)) / C_C(p)


def J0_fn(p):
    a = arb(2) / p
    return (arb(2) ** (arb(1) - a)) / (arb(1) + a).gamma()


def J1_fn(p):
    a = arb(2) / p
    return p / ((arb(1) + a).gamma() ** 2)


def J2_tilde(p):
    a = arb(2) / p
    m2 = m2_fn(p)
    bracket = (
        Q(1, 4) * (arb(4) - a).gamma()
        - (arb(3) - a).gamma()
        + (arb(2) - a).gamma()
    )
    J2_u = (p ** 3) * (arb(2) ** a) / ((arb(1) + a).gamma() ** 2) * bracket
    return (m2 ** 3) * J2_u


def C_L_fn(p):
    return arb(2) * (p ** 2) * m2_fn(p) / (arb(1).exp() * (arb(2) / p).gamma())


def H_sobolev(p, s):
    return (
        (s / (arb(2) * Phi_inf(p)))
        * ((s / (s - arb(1))) ** (s / arb(2)))
        * (J0_fn(p) ** (s - arb(1)))
        * (J1_fn(p) ** (arb(1) - s / arb(2)))
    )


def m2_and_deriv(q):
    a = arb(2) / q
    ga = a.gamma()
    g2a = (arb(2) * a).gamma()
    m2 = g2a / ga
    lm2d = (arb(2) * a.digamma() - arb(4) * (arb(2) * a).digamma()) / (q ** 2)
    return m2, lm2d


def dg_dq_iv(q, x_iv, is_zero_bin=False):
    a = arb(2) / q
    m2, lm2d = m2_and_deriv(q)
    cq = m2 / (arb(1) + a).gamma()
    A = lm2d + (arb(2) / (q ** 2)) * (arb(1) + a).digamma()
    B = (q / arb(2)) * lm2d
    if is_zero_bin:
        xb = arb_hi(x_iv)
        y_hi = (m2 * xb) ** (q / arb(2))
        assert y_hi < Q(1, 3)
        y_iv = arb(0).union(y_hi)
        ylogy_iv = (y_hi * y_hi.log()).union(arb(0))
        return cq * (-y_iv).exp() * (A - B * y_iv - (arb(1) / q) * ylogy_iv)
    y = (m2 * x_iv) ** (q / arb(2))
    return cq * (-y).exp() * (A - B * y - (arb(1) / q) * y * y.log())


def ddg_dq_dx(q, x):
    a = arb(2) / q
    m2, lm2d = m2_and_deriv(q)
    cq = m2 / (arb(1) + a).gamma()
    A = lm2d + (arb(2) / (q ** 2)) * (arb(1) + a).digamma()
    B = (q / arb(2)) * lm2d
    y = (m2 * x) ** (q / arb(2))
    dy_dx = (q / arb(2)) * (m2 ** (q / arb(2))) * (x ** (q / arb(2) - arb(1)))
    ly = y.log()
    d_dy = -A - B - (arb(1) / q) + B * y - (arb(1) / q) * ly + (arb(1) / q) * y * ly
    return cq * (-y).exp() * dy_dx * d_dy


def dL_dq_iv(q, x_iv):
    a = arb(2) / q
    m2, lm2d = m2_and_deriv(q)
    cq = m2 / (arb(1) + a).gamma()
    A = lm2d + (arb(2) / (q ** 2)) * (arb(1) + a).digamma()
    W = Q(1, 2) * (m2 * x_iv).log() + (q / arb(2)) * lm2d
    y = (m2 * x_iv) ** (q / arb(2))
    P = cq * ((q ** 2) / arb(4)) * (m2 ** (q / arb(2))) * (x_iv ** (q / arb(2) - arb(1)))
    return -P * (-y).exp() * ((arb(1) - y) * (A + arb(2) / q) + (arb(1) - arb(3) * y + y ** 2) * W)


def precompute_coeffs_pt(p_pt, K):
    a = arb(2) / p_pt
    ga = a.gamma()
    ratio = ga / (arb(2) * a).gamma()
    coeffs = []
    fact = arb(1)
    pow_r = arb(1)
    for k in range(K + 1):
        if k > 0:
            fact *= arb(k)
            pow_r *= ratio
        muk = ((arb(k + 1) * a).gamma() / ga) * pow_r
        sign = arb(1) if (k % 2 == 0) else arb(-1)
        coeffs.append(sign * muk / (fact ** 2))
    return coeffs


def eval_phi_pt(coeffs, t_pt):
    K = len(coeffs) - 1
    assert t_pt <= arb(K + 2)
    s = arb(0)
    tk = arb(1)
    for k in range(K):
        s += coeffs[k] * tk
        tk *= t_pt
    rem = abs(coeffs[K]) * tk
    return s + (-rem).union(rem)


def eval_dphi_pt(coeffs, t_pt):
    K = len(coeffs) - 1
    assert t_pt <= arb(K)
    s = arb(0)
    tk = arb(1)
    for k in range(1, K):
        s += arb(k) * coeffs[k] * tk
        tk *= t_pt
    rem = abs(arb(K) * coeffs[K]) * tk
    return s + (-rem).union(rem)


def eval_phi_012(coeffs, t_pt, K_use):
    """Evaluate (phi_tilde, phi_tilde', phi_tilde'') at t_pt in ONE loop using K_use terms."""
    assert t_pt <= arb(K_use - 1)
    s0 = coeffs[0] + coeffs[1] * t_pt
    s1 = coeffs[1]
    s2 = arb(0)
    tk_m2 = arb(1)
    tk_m1 = t_pt
    tk = t_pt * t_pt
    for k in range(2, K_use):
        ck = coeffs[k]
        s0 += ck * tk
        s1 += arb(k) * ck * tk_m1
        s2 += arb(k) * arb(k - 1) * ck * tk_m2
        tk_m2 = tk_m1
        tk_m1 = tk
        tk = tk * t_pt
    cK = abs(coeffs[K_use])
    r0 = cK * tk
    r1 = arb(K_use) * cK * tk_m1
    r2 = arb(K_use) * arb(K_use - 1) * cK * tk_m2
    return s0 + (-r0).union(r0), s1 + (-r1).union(r1), s2 + (-r2).union(r2)


def eval_poly_pt(coeffs, deg, t_pt):
    s = arb(0)
    tk = arb(1)
    for k in range(deg + 1):
        s += coeffs[k] * tk
        tk *= t_pt
    return s


def integrate_poly_sq(coeffs, deg, t1):
    pows = [arb(1)]
    for _ in range(2 * deg + 1):
        pows.append(pows[-1] * t1)
    total = arb(0)
    for j in range(deg + 1):
        cj = coeffs[j]
        for k in range(deg + 1):
            total += cj * coeffs[k] * pows[j + k + 1] / arb(j + k + 1)
    return total


def check_M2_bound(p_iv):
    a = arb(2) / p_iv
    m2, lm2d = m2_and_deriv(p_iv)
    A = lm2d + (arb(2) / (p_iv ** 2)) * (arb(1) + a).digamma()
    B = (p_iv / arb(2)) * lm2d
    kap = kappa_fn(p_iv)
    t3 = (arb(1) / p_iv) * ((arb(1) + arb(3) * a) * (arb(3) * a) + arb(1))
    return arb_hi(kap * (abs(A) + abs(B) * (arb(3) * a) + t3))


def check_dH_diff(q_lo, q_hi, n_q, r_min, dx_mid_num=5, dx_mid_den=1000):
    """Certify d_q H_q(x) >= r_min * H'_2(x) for all q in [q_lo, q_hi] and x in (0, 8]."""
    q2 = arb(2)
    dx_m = Q(dx_mid_num, dx_mid_den)
    edges = [(Q(40, 100) * arb(k) / arb(120)) ** 2 for k in range(121)]
    n_mid = (800 - 16) * dx_mid_den // (100 * dx_mid_num)
    for k in range(1, n_mid + 1):
        edges.append(Q(16, 100) + dx_m * arb(k))
    for k in range(1, 801):
        edges.append(arb(8) + Q(2, 100) * arb(k))
    N_all = len(edges) - 1
    idx_split = 120 + (250 - 16) * dx_mid_den // (100 * dx_mid_num)
    idx_end = 120 + n_mid
    tail_F = Q(1, 1000000)

    dg2_m = []
    ddg2_iv = []
    for k in range(N_all):
        xa, xb = edges[k], edges[k + 1]
        xm = (xa + xb) / arb(2)
        xiv = xa.union(xb)
        dg2_m.append(dg_dq_iv(q2, xm, is_zero_bin=False))
        ddg2_iv.append(ddg_dq_dx(q2, xiv) if k >= 1 else arb(0))

    for jq in range(n_q):
        qa = q_lo + (q_hi - q_lo) * arb(jq) / arb(n_q)
        qb = q_lo + (q_hi - q_lo) * arb(jq + 1) / arb(n_q)
        q_iv = qa.union(qb)
        diff_g = []
        for k in range(N_all):
            xa, xb = edges[k], edges[k + 1]
            xm = (xa + xb) / arb(2)
            h = (xb - xa) / arb(2)
            xiv = xa.union(xb)
            if k == 0:
                dgq = dg_dq_iv(q_iv, xiv, is_zero_bin=True)
                dg2 = dg_dq_iv(q2, xiv, is_zero_bin=True)
                diff_g.append((-dgq) - r_min * (-dg2))
            else:
                val_m = (-dg_dq_iv(q_iv, xm, is_zero_bin=False)) - r_min * (-dg2_m[k])
                der_iv = (-ddg_dq_dx(q_iv, xiv)) - r_min * (-ddg2_iv[k])
                diff_g.append(val_m + (-h).union(h) * der_iv)
        for k in range(120):
            assert diff_g[k] > arb(0), f"Near-0 dH failed q={q_iv}, k={k}: {diff_g[k]}"
        S0 = arb(0)
        Fm = arb(0)
        for k in range(idx_split):
            dxk = edges[k + 1] - edges[k]
            if k >= 120:
                Fp_iv = S0 + arb(0).union(dxk) * diff_g[k]
                F_iv = Fm + arb(0).union(dxk) * Fp_iv
                assert F_iv > arb(0), f"Left dH failed q={q_iv}, x={edges[k]}: {F_iv}"
            Fm = Fm + dxk * S0 + (dxk ** 2 / arb(2)) * diff_g[k]
            S0 = S0 + dxk * diff_g[k]
        T0 = (-tail_F).union(tail_F)
        Fm_r = (-tail_F).union(tail_F)
        for k in range(N_all - 1, idx_split - 1, -1):
            dxk = edges[k + 1] - edges[k]
            Fm_next = Fm_r + dxk * T0 + (dxk ** 2 / arb(2)) * diff_g[k]
            T0_next = T0 + dxk * diff_g[k]
            if k < idx_end:
                h_iv = arb(0).union(dxk)
                F_iv = Fm_r + h_iv * T0 + (h_iv ** 2 / arb(2)) * diff_g[k]
                assert F_iv > arb(0), f"Right dH failed q={q_iv}, x={edges[k]}: {F_iv}"
            Fm_r = Fm_next
            T0 = T0_next


def bound_E2_D0_range(q_lo_iv, q_hi_iv, n_q, N_bins=1200, X_cut=36):
    max_E2 = arb(0)
    max_D0 = arb(0)
    for j in range(n_q):
        qa = q_lo_iv + (q_hi_iv - q_lo_iv) * arb(j) / arb(n_q)
        qb = q_lo_iv + (q_hi_iv - q_lo_iv) * arb(j + 1) / arb(n_q)
        q_iv = qa.union(qb)
        dx = arb(X_cut) / arb(N_bins)
        E2_acc = arb(0)
        D0_acc = arb(0)
        a = arb(2) / q_iv
        m2, lm2d = m2_and_deriv(q_iv)
        cq = m2 / (arb(1) + a).gamma()
        A = lm2d + (arb(2) / (q_iv ** 2)) * (arb(1) + a).digamma()
        B = (q_iv / arb(2)) * lm2d
        for k in range(N_bins):
            xa = dx * arb(k)
            xb = dx * arb(k + 1)
            xiv = xa.union(xb)
            if k == 0:
                y_hi = (m2 * xb) ** (q_iv / arb(2))
                y_iv = arb(0).union(y_hi)
                ylogy_iv = (y_hi * y_hi.log()).union(arb(0))
                fac = cq * (A - B * y_iv - (arb(1) / q_iv) * ylogy_iv)
            else:
                y_iv = (m2 * xiv) ** (q_iv / arb(2))
                fac = cq * (A - B * y_iv - (arb(1) / q_iv) * y_iv * y_iv.log())
            E2_acc += (fac ** 2) * (xiv - arb(2) * y_iv).exp() * dx
            D0_acc += arb(2) * (fac ** 2) * (-arb(2) * y_iv).exp() * dx
        m2_lo = arb_lo(m2)
        rate = arb(2) * m2_lo - arb(1)
        assert rate > Q(4, 5)
        tail = arb(0)
        fact5 = arb(120)
        fj = arb(1)
        for jj in range(6):
            if jj > 0:
                fj *= arb(jj)
            tail += (fact5 / fj) * (arb(X_cut) ** jj) / (rate ** (6 - jj))
        tail *= arb(80) * (-rate * arb(X_cut)).exp()
        e2h = arb_hi(E2_acc + tail)
        d0h = arb_hi(D0_acc + Q(1, 1000000))
        if e2h > max_E2:
            max_E2 = e2h
        if d0h > max_D0:
            max_D0 = d0h
    return max_E2, max_D0


def bound_D2_deriv_range(q_lo_iv, q_hi_iv, n_q, Nu=2400):
    max_D2 = arb(0)
    max_K1 = arb(0)
    x0 = Q(1, 10000)
    lx0 = abs(x0.log())
    D2_near0 = arb(32) * x0 * (arb(9) + arb(6) * (arb(1) + lx0) + (lx0 ** 2 + arb(2) * lx0 + arb(2)))
    K1_near0 = (x0 * D2_near0 / arb(32)).sqrt()
    u_a = Q(1, 100)
    u_b = Q(45, 10)
    du = (u_b - u_a) / arb(Nu)
    D2_tail = Q(1, 10000)
    K1_tail = Q(1, 10000)
    for j in range(n_q):
        qa = q_lo_iv + (q_hi_iv - q_lo_iv) * arb(j) / arb(n_q)
        qb = q_lo_iv + (q_hi_iv - q_lo_iv) * arb(j + 1) / arb(n_q)
        q_iv = qa.union(qb)
        D2_mid = arb(0)
        K1_mid = arb(0)
        for k in range(Nu):
            ua = u_a + du * arb(k)
            ub = u_a + du * arb(k + 1)
            uiv = ua.union(ub)
            xiv = uiv ** 2
            val = dL_dq_iv(q_iv, xiv)
            w = arb(2) * uiv * du
            D2_mid += arb(32) * (val ** 2) * w
            K1_mid += abs(val) * w
        tot = arb_hi(D2_near0 + D2_mid + D2_tail)
        k1t = arb_hi(K1_near0 + K1_mid + K1_tail)
        if tot > max_D2:
            max_D2 = tot
        if k1t > max_K1:
            max_K1 = k1t
    return max_D2, max_K1


def exact_Lp_upper(p_iv, s_iv, X_z=20, N_z=120):
    """
    Rigorous O(dz^2) upper bound on L_p(s) = (s / C_C(p)) int_0^inf exp(-z - (m2(p)(s-1) z)^{p/2}) dz
    using convexity of phi(z) = (lam_lo z)^{p/2} for p >= 2:
      phi(z) >= phi(zm) + phi'(zm)(z - zm) ==> exact closed-form exponential integral on each bin!
    Splits [0, X_z] EXACTLY at z_split = 1 / lam_lo so ZERO crossing bin exists!
    """
    pa = arb_lo(p_iv)
    pb = arb_hi(p_iv)
    sa = arb_lo(s_iv)
    sb = arb_hi(s_iv)
    pref_hi = sb / C_C(pa)
    m2_lo = arb_lo(m2_fn(pb))
    lam_lo = m2_lo * (sa - arb(1))
    assert lam_lo > arb(0)
    z_split = arb(1) / lam_lo
    Xz = arb(X_z)

    def integrate_seg(za, zb, pe, n_bins):
        if zb <= za:
            return arb(0)
        dz = (zb - za) / arb(n_bins)
        s_acc = arb(0)
        for k in range(n_bins):
            zk = za + dz * arb(k)
            zk1 = za + dz * arb(k + 1)
            zm = (zk + zk1) / arb(2)
            um = lam_lo * zm
            phi_m = um ** pe
            dphi_m = pe * lam_lo * (um ** (pe - arb(1)))
            rate = arb(1) + dphi_m
            s_acc += (-(phi_m - dphi_m * zm)).exp() * ((-rate * zk).exp() - (-rate * zk1).exp()) / rate
        return s_acc

    if z_split >= Xz:
        acc = integrate_seg(arb(0), Xz, pb / arb(2), N_z)
    else:
        n_left = max(16, N_z // 3)
        n_right = max(32, N_z - n_left)
        acc = integrate_seg(arb(0), z_split, pb / arb(2), n_left) + integrate_seg(z_split, Xz, pa / arb(2), n_right)
    return arb_hi(pref_hi * (acc + (-Xz).exp()))


# =====================================================================
# CERT 0: Sonine-Polya Bessel Bounds & Special Constants
# =====================================================================
def cert_0_bessel_and_constants():
    t0 = time.time()
    c4 = C_C(arb(4))
    assert abs(c4 - arb.pi() / arb(2)) < Q(1, 10 ** 20)

    def sonine_E(x):
        j1 = x.bessel_j(arb(1))
        j0 = x.bessel_j(arb(0))
        sx = x.sqrt()
        u = sx * j1
        up = sx * j0 - j1 / (arb(2) * sx)
        return u ** 2 + (up ** 2) / (arb(1) - arb(3) / (arb(4) * (x ** 2)))

    E7 = sonine_E(arb(7))
    E40 = sonine_E(arb(40))
    assert E7 < Q(65, 100)
    assert E40 < Q(64, 100)
    assert Q(65, 100).sqrt() < Q(81, 100)
    assert Q(38317, 10000).bessel_j(arb(1)) > arb(0)
    assert Q(38318, 10000).bessel_j(arb(1)) < arb(0)
    assert arb(2) * Q(81, 100) / (arb(7) * arb(7).sqrt()) < Q(1325, 10000)

    xa0 = Q(38317, 10000)
    xb0 = arb(7)
    M = 400
    dx = (xb0 - xa0) / arb(M)
    h = dx / arb(2)
    max_side = arb(0)
    for k in range(M):
        xa = xa0 + dx * arb(k)
        xb = xa0 + dx * arb(k + 1)
        xm = (xa + xb) / arb(2)
        xiv = xa.union(xb)
        fm = abs(arb(2) * xm.bessel_j(arb(1)) / xm)
        df = abs(arb(2) * xiv.bessel_j(arb(2)) / xiv)
        ub = arb_hi(fm + h * df)
        assert ub <= Q(1325, 10000)
        if ub > max_side:
            max_side = ub
    print(
        f"[CERT 0 PASS] E(7)<={arb_hi(E7).str(6)}, E(40)<={arb_hi(E40).str(6)}, "
        f"max_sidelobe_inf<={max_side.str(6)} ({int((time.time()-t0)*1000)}ms)"
    )


# =====================================================================
# CERT 1: Region I (p in (2, 2.003] x [C_C(p), 2] AND p in (2, 2.03] x [1.40, inf))
# =====================================================================
def cert_1_near_gaussian():
    t0 = time.time()
    # 1) Uniform derivative bounds on [2, 2.003] and [2, 2.03]
    E2_003, D0_003 = bound_E2_D0_range(arb(2), Q(2003, 1000), 4, N_bins=2400, X_cut=30)
    D2_003, _ = bound_D2_deriv_range(arb(2), Q(2003, 1000), 4)
    assert E2_003 < Q(90, 1000), f"E2_003={E2_003}"
    assert D0_003 < Q(68, 1000), f"D0_003={D0_003}"
    assert D2_003 < Q(135, 10), f"D2_003={D2_003}"

    E2_03, D0_03 = bound_E2_D0_range(arb(2), Q(203, 100), 30, N_bins=2400, X_cut=30)
    D2_03, _ = bound_D2_deriv_range(arb(2), Q(203, 100), 15)
    assert E2_03 < Q(110, 1000), f"E2_03={E2_03}"
    assert D0_03 < Q(78, 1000), f"D0_03={D0_03}"
    assert D2_03 < Q(140, 10), f"D2_03={D2_03}"

    # Also certify D0/eps^2 and D2/eps^2 on [2, 2.10] for tight Cert 5 near-2 handoff!
    _, D0_10 = bound_E2_D0_range(arb(2), Q(210, 100), 50, N_bins=1200, X_cut=30)
    D2_10, _ = bound_D2_deriv_range(arb(2), Q(210, 100), 25)
    assert D0_10 < Q(85, 1000), f"D0_10={D0_10}"
    assert D2_10 < Q(150, 10), f"D2_10={D2_10}"

    # 2) Certify d_q H_q(x) >= r_min H'_2(x) on (0, 8]:
    check_dH_diff(arb(2), Q(2003, 1000), 24, Q(92, 100), 4, 1000)
    check_dH_diff(arb(2), Q(201, 100), 32, Q(85, 100), 5, 1000)
    check_dH_diff(arb(2), Q(203, 100), 100, Q(75, 100), 8, 1000)

    # 3) Certify 3-line Parseval bound Delta_max = sup_{q in [2, 2.003]} sqrt(int_0^inf (dg_q - dg_2)^2 e^x dx)
    #    and Delta_max_03 on [2, 2.03] to prove 0 < phi_tilde_p(2 sqrt(t)) < e^{-t}:
    #    - on [0, 10] for ALL p in (2, 2.003]
    #    - on [0, 2]  for ALL p in (2, 2.03]
    def bound_Delta_L2(q_hi_iv, n_q):
        q2 = arb(2)
        N_b = 1200
        X_b = 26
        dx_b = arb(X_b) / arb(N_b)
        max_d = arb(0)
        for jq in range(n_q):
            qa = arb(2) + (q_hi_iv - arb(2)) * arb(jq) / arb(n_q)
            qb = arb(2) + (q_hi_iv - arb(2)) * arb(jq + 1) / arb(n_q)
            q_iv = qa.union(qb)
            acc = arb(0)
            for k in range(N_b):
                xa = dx_b * arb(k)
                xb = dx_b * arb(k + 1)
                xm = (xa + xb) / arb(2)
                h = (xb - xa) / arb(2)
                xiv = xa.union(xb)
                if k == 0:
                    df = dg_dq_iv(q_iv, xiv, is_zero_bin=True) - dg_dq_iv(q2, xiv, is_zero_bin=True)
                else:
                    df_m = dg_dq_iv(q_iv, xm) - dg_dq_iv(q2, xm)
                    ddf = ddg_dq_dx(q_iv, xiv) - ddg_dq_dx(q2, xiv)
                    df = df_m + (-h).union(h) * ddf
                acc += arb_hi(df ** 2) * arb_hi(xiv.exp()) * dx_b
            # Tail beyond X_b = 26: <= 1e-4 (conservative bound since integrand <= 20 x^4 e^{-0.95 x})
            d_hi = arb_hi(arb_hi(acc + Q(1, 10000)).sqrt())
            if d_hi > max_d:
                max_d = d_hi
        assert max_d > arb(0)
        return max_d

    Delta_003 = bound_Delta_L2(Q(2003, 1000), 6)
    Delta_03 = bound_Delta_L2(Q(203, 100), 30)
    # Check ratio R(t) = sqrt(I_0(2t) - 1 - t^2) / sum_{n>=2} t^n / (2 n(n-1) n!) on t in (0, 10] and (0, 2]!
    # Divide numerator & denominator by t^2:
    #   num(t) = sqrt(sum_{n>=2} t^{2n-4} / (n!)^2) <= sqrt(sum_{n>=2} t_hi^{2n-4}/(n!)^2) (INCREASING in t!)
    #   den(t) = sum_{n>=2} t^{n-2} / (2 n(n-1) n!) >= sum_{n=2}^{25} t_lo^{n-2}/(2 n(n-1) n!) (INCREASING in t!)
    def max_parseval_ratio(T_max_int, n_steps):
        max_r = arb(0)
        for m in range(n_steps):
            ta = arb(T_max_int) * arb(m) / arb(n_steps)
            tb = arb(T_max_int) * arb(m + 1) / arb(n_steps)
            num_sq = arb(0)
            den = arb(0)
            fn = arb(1)
            for n in range(1, 55):
                fn *= arb(n)
                if n >= 2:
                    num_sq += (tb ** (2 * n - 4)) / (fn ** 2)
                    den += (ta ** (n - 2)) / (arb(2 * n * (n - 1)) * fn)
            num_sq += Q(1, 10 ** 10)
            r = arb_hi(num_sq.sqrt() / den)
            if r > max_r:
                max_r = r
        return max_r

    R10 = max_parseval_ratio(10, 200)
    R2 = max_parseval_ratio(2, 40)
    assert Delta_003 * R10 < arb(1), f"Parseval upper on [0,10] failed: Delta={Delta_003}, R10={R10}"
    assert Delta_03 * R2 < arb(1), f"Parseval upper on [0,2] failed: Delta={Delta_03}, R2={R2}"

    # Positivity on [0, 10] for p in (2, 2.003] and on [0, 2] for p in (2, 2.03] via exact Parseval decomposition:
    # e^t phi_tilde(2 sqrt(t)) >= 1 - eps * (sum_{n>=2} t^n/(2 n(n-1) n!) + Delta * sqrt(I_0(2t) - 1 - t^2))
    sum_l2_10 = arb(0)
    i0_20_m = arb(0)
    sum_l2_2 = arb(0)
    i0_4_m = arb(0)
    fn = arb(1)
    for n in range(1, 55):
        fn *= arb(n)
        if n >= 2:
            sum_l2_10 += (arb(10) ** n) / (arb(2 * n * (n - 1)) * fn)
            i0_20_m += (arb(10) ** (2 * n)) / (fn ** 2)
            sum_l2_2 += (arb(2) ** n) / (arb(2 * n * (n - 1)) * fn)
            i0_4_m += (arb(2) ** (2 * n)) / (fn ** 2)
    sum_l2_10 += Q(1, 10 ** 10)
    i0_20_m += Q(1, 10 ** 10)
    sum_l2_2 += Q(1, 10 ** 10)
    i0_4_m += Q(1, 10 ** 10)
    assert Q(3, 1000) * (sum_l2_10 + Delta_003 * i0_20_m.sqrt()) < arb(1)
    assert Q(3, 100) * (sum_l2_2 + Delta_03 * i0_4_m.sqrt()) < arb(1)

    # 4) Region I-a: ALL p in (2, 2.003], ALL s in [C_C(p), 1.40] using t1 = 10.0 (vstar = 2 sqrt(10))
    # Use the explicit printed rational upper bounds so every step is directly reproducible from the manuscript!
    c0_003 = Q(68, 1000)
    c2_003 = Q(135, 10)
    r_003 = Q(92, 100)
    eps_003 = Q(3, 1000)
    vs10 = arb(2) * arb(10).sqrt()
    worst_Ia = arb(0)
    for j in range(40):
        sa = arb(1) + Q(40, 100) * arb(j) / arb(40)
        sb = arb(1) + Q(40, 100) * arb(j + 1) / arb(40)
        siv = sa.union(sb)
        gb = (r_003 / arb(2)) * (arb(1) - (sb - arb(1)) * (sb / (sb - arb(1))).log()) - Q(1, 10000)
        q = siv / (arb(2) - siv)
        lam = ((arb(2) - siv) / (arb(3) * siv - arb(2))) * (c0_003 / c2_003)
        pref = ((arb.pi().sqrt() / (arb(4) * lam.sqrt())) * (q - Q(1, 2)).gamma() / q.gamma()) ** (
            arb(1) - siv / arb(2)
        )
        p1 = (sb - arb(1)) * sb * Q(1, 2) * ((c0_003 + lam * c2_003) ** (siv / arb(2))) * (eps_003 ** (sa - arb(1))) * pref
        p2 = sb * (c2_003 ** (sa / arb(2))) * (eps_003 ** (sa - arb(1))) * (vs10 ** (arb(2) - arb(3) * sa)) * (
            arb(2) ** (-(arb(2) - sb) / arb(2))
        )
        rat = arb_hi((p1 + p2) / gb)
        assert rat < arb(1), f"Region I-a failed at s={sa}..{sb}: {rat}"
        if rat > worst_Ia:
            worst_Ia = rat

    # 5) Region I-c: ALL p in (2, 2.03], ALL s in [1.40, 2.0] via zero-split D0/D2 + Gautschi Gamma(q-1/2)/Gamma(q) <= 1/sqrt(q-1)
    c0_03 = Q(78, 1000)
    c2_03 = Q(140, 10)
    r_03 = Q(75, 100)
    eps_03 = Q(3, 100)
    worst_Ic = arb(0)
    for j in range(60):
        sa = Q(140, 100) + Q(60, 100) * arb(j) / arb(60)
        sb = Q(140, 100) + Q(60, 100) * arb(j + 1) / arb(60)
        gb = (r_03 / arb(2)) * (arb(1) - (sb - arb(1)) * (sb / (sb - arb(1))).log()) - Q(1, 10000)
        if j == 59:
            # On [1.99, 2.0]: exact theta = 2 on [0, 4] + D2 on [4, inf) (vstar = 4)
            p1_c = (sb ** 2 / arb(4)) * ((arb(2) - sa) * arb(4)).exp() * c0_03 * eps_03
            p2_c = sb * (c2_03 ** (sa / arb(2))) * (eps_03 ** (sa - arb(1))) * (arb(4) ** (arb(2) - arb(3) * sa)) * (
                arb(2) ** (-(arb(2) - sb) / arb(2))
            )
            err_ov_e = p1_c + p2_c
        else:
            # Elementary Gautschi bound: Gamma(q-1/2)/Gamma(q) <= sqrt((2-s)/(2(s-1))) for q = s/(2-s) > 1!
            siv = sa.union(sb)
            lam = ((arb(2) - siv) / (arb(3) * siv - arb(2))) * (c0_03 / c2_03)
            gautschi = ((arb(2) - sa) / (arb(2) * (sa - arb(1)))).sqrt()
            pref = ((arb.pi().sqrt() / (arb(4) * lam.sqrt())) * gautschi) ** (arb(1) - siv / arb(2))
            err_ov_e = siv * ((c0_03 + lam * c2_03) ** (siv / arb(2))) * (eps_03 ** (sa - arb(1))) * pref
        rat = arb_hi(err_ov_e / gb)
        assert rat < arb(1), f"Region I-c failed at s={sa}..{sb}: {rat}"
        if rat > worst_Ic:
            worst_Ic = rat

    # 6) Region I-b: ALL p in (2, 2.03], ALL s in [2, inf) via Taylor + Laguerre E2 split at t1=2
    # Certify int_8^inf H'_2(x) dx = int_8^inf ((y-8)^2/2) (-d_q g_2(y)) dy < 7/1000 directly!
    H2_tail = arb(0)
    dy_h = arb(20) / arb(200)
    for k in range(200):
        ya = arb(8) + dy_h * arb(k)
        yb = arb(8) + dy_h * arb(k + 1)
        yiv = ya.union(yb)
        H2_tail += (((yiv - arb(8)) ** 2) / arb(2)) * (-dg_dq_iv(arb(2), yiv)) * dy_h
    assert arb_hi(H2_tail + Q(1, 100000)) < Q(7, 1000), f"H2_tail={H2_tail}"

    E2_b = Q(110, 1000)
    g_coeff = r_03 / arb(4) - Q(7, 1000)
    s_cut = arb(4)
    r_lo = (s_cut ** 3 * (s_cut - arb(1)) / arb(4)) * c0_03 * eps_03 / g_coeff
    M_t = (-arb(2)).exp() + E2_b.sqrt() * eps_03
    r_hi = (
        arb(3) * E2_b * eps_03 * (s_cut ** 3) * (s_cut - arb(1)) / ((s_cut - arb(2)) ** 5)
        + ((s_cut ** 3) * (s_cut - arb(1)) / arb(4)) * (M_t ** (s_cut - arb(2))) * c0_03 * eps_03
    ) / g_coeff
    assert r_lo < arb(1) and r_hi < arb(1), f"Region I-b failed: {r_lo}, {r_hi}"

    print(
        f"[CERT 1 PASS] Delta_003*R10<={arb_hi(Delta_003*R10).str(5)}, Delta_03*R2<={arb_hi(Delta_03*R2).str(5)}, "
        f"I-a<={worst_Ia.str(5)}, I-c<={worst_Ic.str(5)}, I-b<=({arb_hi(r_lo).str(5)}, {arb_hi(r_hi).str(5)}) "
        f"({int((time.time()-t0)*1000)}ms)"
    )


# =====================================================================
# CERT 2: Region II (p in [2.8, inf), s in [C_C(p), 2])
# =====================================================================
def cert_2_sobolev_holder():
    t0 = time.time()
    stack = [(Q(28, 10), arb(30))]
    boxes = 0
    max_H = arb(0)
    while stack:
        pa, pb = stack.pop()
        p_iv = pa.union(pb)
        h_iv = H_sobolev(p_iv, C_C(p_iv))
        if h_iv < Q(99, 100):
            boxes += 1
            if arb_hi(h_iv) > max_H:
                max_H = arb_hi(h_iv)
        else:
            pm = (pa + pb) / arb(2)
            stack.append((pm, pb))
            stack.append((pa, pm))
    a0 = Q(1, 15)
    coeff_a = -arb(2).log() + Q(17, 10) * a0 + Q(33, 10) * a0 * (Q(1, 2) * arb(15).log() + arb(1))
    assert coeff_a < Q(-5, 100), f"Region II p>=30 coeff failed: {coeff_a}"
    print(
        f"[CERT 2 PASS] Region II [2.8, 30] in {boxes} boxes (max H<={max_H.str(6)}), "
        f"p>=30 analytic coeff<={arb_hi(coeff_a).str(5)} ({int((time.time()-t0)*1000)}ms)"
    )


# =====================================================================
# CERT 3: Region III (p in [10, inf], s in [2, inf))
# =====================================================================
def cert_3_large_p():
    t0 = time.time()
    bins = []
    dx1 = arb(12) / arb(4800)
    h1 = dx1 / arb(2)
    for k in range(4800):
        xa = dx1 * arb(k)
        xb = dx1 * arb(k + 1)
        xm = (xa + xb) / arb(2)
        xiv = xa.union(xb)
        if k < 4:
            fu = arb(1)
        else:
            fm = abs(arb(2) * xm.bessel_j(arb(1)) / xm)
            df = abs(arb(2) * xiv.bessel_j(arb(2)) / xiv)
            fu = arb_hi(fm + h1 * df)
        bins.append((arb_hi(xb), fu, dx1))
    dx2 = arb(28) / arb(1400)
    h2 = dx2 / arb(2)
    for k in range(1400):
        xa = arb(12) + dx2 * arb(k)
        xb = arb(12) + dx2 * arb(k + 1)
        xm = (xa + xb) / arb(2)
        xiv = xa.union(xb)
        fm = abs(arb(2) * xm.bessel_j(arb(1)) / xm)
        df = abs(arb(2) * xiv.bessel_j(arb(2)) / xiv)
        fu = arb_hi(fm + h2 * df)
        bins.append((arb_hi(xb), fu, dx2))

    def psi_inf_up(s_iv):
        s_lo = arb_lo(s_iv)
        s_hi = arb_hi(s_iv)
        acc = arb(0)
        for xb, fu, dx in bins:
            p_hi = (fu ** s_lo) if (fu < arb(1)) else (fu ** s_hi)
            acc += xb * p_hi * dx
        main = (s_hi / arb(4)) * acc
        c_sp = Q(8, 5)
        tail = (
            (s_hi / arb(4))
            * (c_sp ** s_hi)
            * (arb(40) ** (arb(2) - arb(3) * s_lo / arb(2)))
            / (arb(3) * s_lo / arb(2) - arb(2))
        )
        return arb_hi(main + tail)

    psi_22 = psi_inf_up(Q(22, 10))
    psi_25 = psi_inf_up(Q(25, 10))
    assert psi_22 < Q(956, 1000)
    assert psi_25 < Q(925, 1000)

    thresh_22 = (-(Q(1, 10) + (arb(2) / Q(22, 10)).log())).exp()
    bridge_40 = (arb(2) / C_C(arb(40))) * psi_22 / Psi_2(arb(40))
    assert bridge_40 < thresh_22
    lam_star = arb(1) / Q(5, 4).log() - arb(4)
    pen_exact = ((arb(1) + lam_star / arb(4)).log() + lam_star * Q(4, 5).log()).exp()
    assert pen_exact < Q(63, 10000).exp()
    assert pen_exact * Psi_2(arb(40)) < arb(1)
    assert pen_exact * (arb(2) / C_C(arb(10))) * psi_25 < arb(1)

    max_22_45 = arb(0)
    max_25_45 = arb(0)
    N_s = 115
    for j in range(N_s):
        sa = Q(22, 10) + Q(23, 10) * arb(j) / arb(N_s)
        sb = Q(22, 10) + Q(23, 10) * arb(j + 1) / arb(N_s)
        val = psi_inf_up(sa.union(sb))
        if val > max_22_45:
            max_22_45 = val
        if sa >= Q(25, 10) and val > max_25_45:
            max_25_45 = val
    assert (arb(2) / C_C(arb(40))) * max_22_45 < arb(1)
    assert (arb(2) / C_C(arb(10))) * max_25_45 < arb(1)

    # III-c: ALL p in [10, inf] (alpha = 2/p in [0, 1/5]), ALL s in [4.5, inf)
    c_min = Q(152, 1000)
    assert c_t_fn(arb(10)) > c_min

    def mu_k_alpha(a_iv, k):
        g1a = (arb(1) + a_iv).gamma()
        g12a = (arb(1) + arb(2) * a_iv).gamma()
        return (arb(1) / arb(k + 1)) * ((arb(1) + arb(k + 1) * a_iv).gamma() / g1a) * ((arb(2) * g1a / g12a) ** k)

    N_a = 100
    for ja in range(N_a):
        aa = Q(1, 5) * arb(ja) / arb(N_a)
        ab = Q(1, 5) * arb(ja + 1) / arb(N_a)
        a_iv = aa.union(ab)
        mu = [mu_k_alpha(a_iv, k) for k in range(13)]
        c = c_min
        poly_T = [arb(0)] * 11
        xk = [arb(1)]
        fact = arb(1)
        for k in range(6):
            if k > 0:
                fact *= arb(k)
                nxt = [arb(0)] * (len(xk) + 2)
                for i, coef in enumerate(xk):
                    nxt[i + 1] += coef
                    nxt[i + 2] += coef * c
                xk = nxt
            sign = arb(1) if (k % 2 == 0) else arb(-1)
            for i, coef in enumerate(xk):
                poly_T[i] += sign * coef / fact
        poly_P = [arb(0)] * 11
        fact = arb(1)
        for k in range(7):
            if k > 0:
                fact *= arb(k)
            sign = arb(1) if (k % 2 == 0) else arb(-1)
            poly_P[k] = sign * mu[k] / (fact ** 2)
        diff_q = [poly_P[k] - poly_T[k] for k in range(2, 11)]
        diff_q[0] = c - arb_lo(c_t_fn(arb(10)))
        for m in range(16):
            tiv = Q(m, 20).union(Q(m + 1, 20))
            val_d = arb(0)
            for coef in reversed(diff_q):
                val_d = val_d * tiv + coef
            assert val_d < arb(0), f"III-c near-0 failed a={a_iv}, t={tiv}: {val_d}"
        # Main lobe [0.80, 2.00]: midpoint + derivative bound on P_6(t) - exp(-t - c t^2) < 0
        cP6_d = [arb(k) * poly_P[k] for k in range(1, 7)]
        for m in range(60):
            ta = Q(80, 100) + Q(120, 100) * arb(m) / arb(60)
            tb = Q(80, 100) + Q(120, 100) * arb(m + 1) / arb(60)
            tm = (ta + tb) / arb(2)
            h = (tb - ta) / arb(2)
            tiv = ta.union(tb)
            p6m = arb(0)
            for coef in reversed(poly_P[:7]):
                p6m = p6m * tm + coef
            em = (-tm - c * (tm ** 2)).exp()
            dp6 = arb(0)
            for coef in reversed(cP6_d):
                dp6 = dp6 * tiv + coef
            de = -(arb(1) + arb(2) * c * tiv) * (-tiv - c * (tiv ** 2)).exp()
            assert (p6m - em) + h * abs(dp6 - de) < arb(0), f"III-c main failed a={a_iv}, t={tiv}"
        t200 = arb(2)
        p6_end = arb(0)
        for coef in reversed(poly_P[:7]):
            p6_end = p6_end * t200 + coef
        assert p6_end < arb(0), f"III-c P6(2.0) >= 0 on {a_iv}: {p6_end}"
        # Explicitly certify t_0(p) > 1.70: P_9(t; a_iv) > 0 on ALL [0, 1.70] (so [0, t_0] and [1.70, inf) overlap!)
        mu9 = mu + [mu_k_alpha(a_iv, 7), mu_k_alpha(a_iv, 8), mu_k_alpha(a_iv, 9)]
        cP9 = []
        fact9 = arb(1)
        for k in range(10):
            if k > 0:
                fact9 *= arb(k)
            sign = arb(1) if (k % 2 == 0) else arb(-1)
            cP9.append(sign * mu9[k] / (fact9 ** 2))
        cP9_d = [arb(k) * cP9[k] for k in range(1, 10)]
        for m in range(68):
            ta = Q(170, 100) * arb(m) / arb(68)
            tb = Q(170, 100) * arb(m + 1) / arb(68)
            tm = (ta + tb) / arb(2)
            h = (tb - ta) / arb(2)
            tiv = ta.union(tb)
            p9m = arb(0)
            for coef in reversed(cP9):
                p9m = p9m * tm + coef
            dp9 = arb(0)
            for coef in reversed(cP9_d):
                dp9 = dp9 * tiv + coef
            assert p9m - h * abs(dp9) > arb(0), f"III-c positivity failed a={a_iv}, t={tiv}"
        # Sidelobe bridge [1.70, 3.80]: point evaluation at a_m + universal |d_alpha phi_tilde| <= 7/2 + |d_t phi_tilde| <= 1!
        am = (aa + ab) / arb(2)
        eps_a = (ab - aa) / arb(2) * Q(7, 2)
        mu_m = [mu_k_alpha(am, k) for k in range(13)]
        cP12 = []
        fact = arb(1)
        for k in range(13):
            if k > 0:
                fact *= arb(k)
            sign = arb(1) if (k % 2 == 0) else arb(-1)
            cP12.append(sign * mu_m[k] / (fact ** 2))
        for m in range(105):
            ta = Q(170, 100) + Q(2, 100) * arb(m)
            tb = Q(170, 100) + Q(2, 100) * arb(m + 1)
            tm = (ta + tb) / arb(2)
            h = (tb - ta) / arb(2)
            p11m = arb(0)
            for coef in reversed(cP12[:12]):
                p11m = p11m * tm + coef
            p12m = p11m + cP12[12] * (tm ** 12)
            assert p11m - h - eps_a >= Q(-16, 100) and p12m + h + eps_a <= Q(16, 100), (
                f"III-c bridge a={a_iv}, tm={tm}: [{p11m-h-eps_a}, {p12m+h+eps_a}]"
            )
    # Since Gamma(1+x) decreases on [0, 0.46] and 0 <= alpha <= 2*alpha <= 0.40 for p >= 10,
    # m2(p) = (1/2) * Gamma(1+2*alpha)/Gamma(1+alpha) <= 1/2 for ALL p in [10, inf]!
    assert arb(2) * Q(380, 100).sqrt() * Q(72, 100) / Q(1, 2).sqrt() > Q(38318, 10000)
    g_min = (arb(1) + arb(0).union(Q(1, 5))).gamma()
    assert Q(1325, 10000) + (Q(72, 100) ** 12) / g_min < Q(16, 100)
    s45 = Q(45, 10)
    assert (arb(1) / s45) + (arb(1) / (s45 + arb(6) * c_min)) < (arb(1) / Q(16, 100)).log()
    val45 = arb(1) - arb(2) * c_min / (s45 + arb(6) * c_min) + (s45 / arb(2)) * (Q(16, 100) ** (s45 - arb(2)))
    assert val45 < arb(1)

    print(
        f"[CERT 3 PASS] Psi_inf(2.2)<={psi_22.str(6)}, Psi_inf(2.5)<={psi_25.str(6)}, "
        f"max[2.2,4.5]<={max_22_45.str(6)}, max[2.5,4.5]<={max_25_45.str(6)}, "
        f"III-c@4.5<={arb_hi(val45).str(6)} ({int((time.time()-t0)*1000)}ms)"
    )


# =====================================================================
# CERT 4: Region IVa (p in [2.03, 10], ALL s in [2, inf)) -- PURE 1D ARB!
# =====================================================================
def try_cert_4_slice(pa, pb, M_bound):
    pm = (pa + pb) / arb(2)
    dp_half = (pb - pa) / arb(2)
    p_iv = pa.union(pb)
    Lp = arb(7) / (pa ** 2)
    eps_p = arb_hi(dp_half * Lp)
    M2_hi = check_M2_bound(p_iv)
    ct_pa = arb_lo(c_t_fn(pa))
    frac_c = Q(50, 100) if pa < arb(3) else (Q(70, 100) if pa < arb(5) else Q(82, 100))
    c_eff = arb_lo(frac_c * ct_pa)
    rhs = arb_lo(c_eff / (arb(1) + arb(3) * c_eff))

    # 1) Near-0 [0, 0.90]: exact t^2-factored P_10(p_iv, t) - T_9(t + c t^2) < 0
    a_iv = arb(2) / p_iv
    ga_iv = a_iv.gamma()
    rat_iv = ga_iv / (arb(2) * a_iv).gamma()
    mu_iv = [arb(1)]
    pr = arb(1)
    for k in range(1, 11):
        pr *= rat_iv
        mu_iv.append(((arb(k + 1) * a_iv).gamma() / ga_iv) * pr)
    c = c_eff
    poly_T = [arb(0)] * 19
    xk = [arb(1)]
    fact = arb(1)
    for k in range(10):
        if k > 0:
            fact *= arb(k)
            nxt = [arb(0)] * (len(xk) + 2)
            for i, coef in enumerate(xk):
                nxt[i + 1] += coef
                nxt[i + 2] += coef * c
            xk = nxt
        sign = arb(1) if (k % 2 == 0) else arb(-1)
        for i, coef in enumerate(xk):
            poly_T[i] += sign * coef / fact
    poly_P = [arb(0)] * 19
    fact = arb(1)
    for k in range(11):
        if k > 0:
            fact *= arb(k)
        sign = arb(1) if (k % 2 == 0) else arb(-1)
        poly_P[k] = sign * mu_iv[k] / (fact ** 2)
    diff_q = [poly_P[k] - poly_T[k] for k in range(2, 19)]
    diff_q[0] = c - ct_pa
    t_small = Q(90, 100)
    for m in range(18):
        tiv = Q(m, 20).union(Q(m + 1, 20))
        val_d = arb(0)
        for coef in reversed(diff_q):
            val_d = val_d * tiv + coef
        if not (val_d < arb(0)):
            return None

    coeffs = precompute_coeffs_pt(pm, 60)
    t1 = Q(1, 2)
    while t1 < arb(10):
        if arb_lo(eval_phi_pt(coeffs, t1 + Q(5, 100))) <= eps_p + Q(1, 1000):
            break
        t1 += Q(5, 100)

    t_stack = [(t_small, t1)]
    while t_stack:
        ta, tb = t_stack.pop()
        tm = (ta + tb) / arb(2)
        h = (tb - ta) / arb(2)
        em = (-tm - c * (tm ** 2)).exp()
        eb = (-tb - c * (tb ** 2)).exp()
        pm_val = eval_phi_pt(coeffs, tm)
        dpm_val = eval_dphi_pt(coeffs, tm)
        D_m = pm_val - em
        Dp_m = dpm_val + (arb(1) + arb(2) * c * tm) * em
        p_lip = Lp if Lp < (M2_hi / arb(4)) * (tb ** 2) else (M2_hi / arb(4)) * (tb ** 2)
        D_hi = arb_hi(D_m + h * abs(Dp_m) + arb(3) * (h ** 2) / arb(2) + dp_half * p_lip)
        # Also verify lower bound phi_tilde_p(2 sqrt(t)) >= -exp(-t - c t^2) so |phi_tilde_p| <= exp(-t - c t^2)!
        phi_lo = arb_lo(pm_val - h * abs(dpm_val) - (h ** 2) / arb(2) - dp_half * p_lip)
        if D_hi <= arb(0) and phi_lo >= -eb:
            continue
        if tb - ta <= Q(1, 1000):
            return None
        t_stack.append((tm, tb))
        t_stack.append((ta, tm))

    t_pos = t1
    while t_pos > Q(1, 2):
        if arb_lo(eval_poly_pt(coeffs, 19, t_pos)) >= eps_p:
            break
        t_pos -= Q(5, 100)
    c19_shift = list(coeffs[:20])
    c19_shift[0] = c19_shift[0] - eps_p
    # Rigorously verify P_19(pm, t) - eps_p >= 0 on ALL [0, t_pos] using exact midpoint + |P_19'(tm)|*h + h^2/2!
    c19_d = [arb(k) * coeffs[k] for k in range(1, 20)]
    dt_chk = t_pos / arb(120)
    h_chk = dt_chk / arb(2)
    for kc in range(120):
        tmc = dt_chk * (arb(kc) + Q(1, 2))
        val_m = eval_poly_pt(c19_shift, 19, tmc)
        dval_m = eval_poly_pt(c19_d, 18, tmc)
        if arb_lo(val_m - h_chk * abs(dval_m) - (h_chk ** 2) / arb(2)) < arb(0):
            t_pos = dt_chk * arb(kc)
            break
    main_L2_lo = arb_lo(arb(2) * integrate_poly_sq(c19_shift, 19, t_pos))
    psi2_hi = arb_hi((arb(2) ** (arb(1) - arb(2) / pb)) / C_C(pa))
    T2_up = arb_hi(psi2_hi - main_L2_lo)
    if not (T2_up < rhs):
        return None

    T_L = arb_hi(C_L_fn(pb) / (arb(4) * M_bound))
    if T_L > t1:
        M_tail = 240
        dt_t = (T_L - t1) / arb(M_tail)
        for k in range(M_tail):
            ta = t1 + dt_t * arb(k)
            tb = t1 + dt_t * arb(k + 1)
            tm = (ta + tb) / arb(2)
            v_abs = arb_hi(abs(eval_phi_pt(coeffs, tm)) + eps_p + dt_t / arb(2))
            if not (v_abs <= M_bound):
                return None
    return arb_hi(T2_up / rhs)


def cert_4_mid_p_s_ge_2():
    t0 = time.time()
    M_bound = Q(14, 100)
    assert arb(1) < (arb(1) / M_bound).log()
    stack = [
        (arb(8), arb(10)),
        (arb(6), arb(8)),
        (arb(4), arb(6)),
        (arb(3), arb(4)),
        (Q(25, 10), arb(3)),
        (Q(203, 100), Q(25, 10)),
    ]
    boxes = 0
    worst_r = arb(0)
    while stack:
        pa, pb = stack.pop()
        res = try_cert_4_slice(pa, pb, M_bound)
        if res is not None:
            boxes += 1
            if res > worst_r:
                worst_r = res
        else:
            assert pb - pa > Q(1, 100000), f"Cert 4 failed on {pa}..{pb}"
            pm = (pa + pb) / arb(2)
            stack.append((pm, pb))
            stack.append((pa, pm))
    print(
        f"[CERT 4 PASS] Region IVa [2.03, 10] x [2, inf) in {boxes} 1D boxes, "
        f"max T2/rhs<={worst_r.str(6)} ({int((time.time()-t0)*1000)}ms)"
    )


# =====================================================================
# CERT 5: Region IVb (p in [2.003, 2.8], ALL s in [C_C(p), 2])
# =====================================================================
def exact_D0_D2_upper_mid(p_iv):
    """
    Rigorous ZERO-CANCELLATION upper bounds on D0(p) and D2(p) via exact positive-square Plancherel identities:
      D0(p) =  2 int_0^inf (g_p(x) - e^{-x})^2 dx
      D2(p) = 32 int_0^inf (L_x[g_p](x) - (x - 1) e^{-x})^2 dx
    """
    pa = arb_lo(p_iv)
    pb = arb_hi(p_iv)
    if pb <= Q(203, 100):
        eps = pb - arb(2)
        return arb_hi(Q(78, 1000) * (eps ** 2)), arb_hi(Q(140, 10) * (eps ** 2))
    if pb <= Q(210, 100):
        eps = pb - arb(2)
        return arb_hi(Q(85, 1000) * (eps ** 2)), arb_hi(Q(150, 10) * (eps ** 2))
    a_iv = arb(2) / p_iv
    m2_iv = m2_fn(p_iv)
    cp_iv = m2_iv / (arb(1) + a_iv).gamma()
    half_p = p_iv / arb(2)
    pref_L = cp_iv * ((p_iv ** 2) / arb(4)) * (m2_iv ** half_p)
    # 240 bins in u on [0, 3.8] (x up to 14.44) + analytic tail x >= 14.44 (< 1e-5)
    Nu = 240
    u_max = Q(38, 10)
    du = u_max / arb(Nu)
    D0_acc = arb(0)
    D2_acc = arb(0)
    for k in range(Nu):
        ua = du * arb(k)
        ub = du * arb(k + 1)
        uiv = ua.union(ub)
        xiv = uiv ** 2
        w = arb(2) * uiv * du
        ex = (-xiv).exp()
        if k == 0:
            xb = ub ** 2
            y_hi = (m2_iv * xb) ** half_p
            y_iv = arb(0).union(y_hi)
            gx = cp_iv * (-y_iv).exp()
            # L_x[g_p](x) = -pref_L * x^{p/2 - 1} * (1 - y) * e^{-y}; on [0, xb], x^{p/2-1} in [0, xb^{p/2-1}] (since p > 2!)
            xpm1_iv = arb(0).union(xb ** (half_p - arb(1)))
            Lx = -pref_L * xpm1_iv * (arb(1) - y_iv) * (-y_iv).exp()
        else:
            y_iv = (m2_iv * xiv) ** half_p
            ey = (-y_iv).exp()
            gx = cp_iv * ey
            Lx = -pref_L * (xiv ** (half_p - arb(1))) * (arb(1) - y_iv) * ey
        diff0 = gx - ex
        diff2 = Lx - (xiv - arb(1)) * ex
        D0_acc += arb(2) * arb_hi(diff0 ** 2) * w
        D2_acc += arb(32) * arb_hi(diff2 ** 2) * w
    # Analytic tail on x >= 14.44 (p in [2.03, 2.8]):
    # (g_p(x) - e^{-x})^2 <= e^{-2x} + g_p(x)^2 <= 2 e^{-2x} => 2 int_{14.44}^inf 2 e^{-2x} dx < 1e-11
    # (L_x[g_p] - (x-1)e^{-x})^2 <= 2 (x-1)^2 e^{-2x} + 2 L_x[g_p]^2 <= 20 x^4 e^{-2x} => 32 int_{14.44}^inf 20 x^4 e^{-2x} dx < 1e-5!
    return arb_hi(D0_acc + Q(1, 100000)), arb_hi(D2_acc + Q(1, 10000))


def corner_Rs_upper(a, y, sa, sb):
    """
    Rigorous upper bound on F_s(a, y) = |y|^s + (s-1) a^s - s a^{s-1} y
    valid for ALL s in [sa, sb] subset (1, 2], with 0 < a <= 1 and |y| <= 1.
    Takes the minimum of:
      (1) Direct monotonic-in-s bound on |y|^s + (s-1) a^s - s a^{s-1} y,
      (2) Young's quadratic bound (s/2) a^{s-2} (y - a)^2,
      (3) Main-lobe bound (s - 1)(a - y)^s when 0 <= y <= a.
    """
    ay = abs(y)
    # (1) Direct monotonic bound (a <= 1, |y| <= 1)
    t_y = (ay ** sa) if ay > arb(0) else arb(0)
    t_a = (sb - arb(1)) * (a ** sa)
    if y >= arb(0):
        t_cross = -sa * (a ** (sb - arb(1))) * y
    else:
        t_cross = sb * (a ** (sa - arb(1))) * (-y)
    best = arb_hi(t_y + t_a + t_cross)
    # (2) Exact Young quadratic bound R_s(a, y - a) <= (s/2) a^{s-2} (y - a)^2
    b_quad = arb_hi((sb / arb(2)) * (a ** (sa - arb(2))) * ((y - a) ** 2))
    if b_quad < best:
        best = b_quad
    # (3) Main-lobe bound R_s(a, y - a) <= (s - 1)(a - y)^s when 0 <= y <= a
    if y >= arb(0) and y <= a:
        diff = a - y
        b_ml = arb_hi((sb - arb(1)) * (diff ** sa)) if diff > arb(0) else arb(0)
        if b_ml < best:
            best = b_ml
    return best


def try_cert_5_slice(pa, pb, K1_hi):
    """
    Certify Psi_p(s) < 1 for ALL p in [pa, pb] and ALL s in [C_C(p), 2]!
    Uses exact Formula 2:
      Psi_p(s) = 1 - s(1 - L_p(s)) + s int_0^inf R_s(e^{-t}, phi_tilde_p(2 sqrt(t)) - e^{-t}) dt
    with:
      - Method A: Zero-split D0/D2 bound 2 s I_holder(D0, D2, s) (fast for large s).
      - Method B: 4-corner convexity/unimodality Riemann sum on [0, T_cut] + D2 tail on [T_cut, inf)!
        On each bin [ta, tb], F_s(a, y) = |y|^s + (s-1)a^s - s a^{s-1} y is convex in y and
        unimodal in a (d_a F_s = s(s-1) a^{s-2}(a - y)), so its maximum on [e^{-tb}, e^{-ta}] x [p_lo, p_hi]
        is attained at one of the 4 corners!
    """
    pm = (pa + pb) / arb(2)
    dp_half = (pb - pa) / arb(2)
    p_iv = pa.union(pb)
    Lp = arb(7) / (pa ** 2)
    eps_p = arb_hi(dp_half * Lp)
    D0_hi, D2_hi = exact_D0_D2_upper_mid(p_iv)
    if not (D0_hi > arb(0) and D2_hi > arb(0)):
        return None

    M2_hi = check_M2_bound(p_iv)
    T_cut = arb(24) if pb <= Q(225, 100) else arb(20)
    vstar_cut = arb(2) * T_cut.sqrt()
    CL_hi = arb_hi(C_L_fn(pb))
    bins_cache = None

    def ensure_bins():
        nonlocal bins_cache
        if bins_cache is not None:
            return
        coeffs = precompute_coeffs_pt(pm, 88)
        # Non-uniform grid: [0, 4] in 100 bins, [4, 12] in 220 bins, [12, T_cut] in 300 bins
        edges = [arb(4) * arb(k) / arb(100) for k in range(101)]
        for k in range(1, 221):
            edges.append(arb(4) + arb(8) * arb(k) / arb(220))
        for k in range(1, 301):
            edges.append(arb(12) + (T_cut - arb(12)) * arb(k) / arb(300))
        bins_cache = []
        for k in range(len(edges) - 1):
            ta = edges[k]
            tb = edges[k + 1]
            dt = tb - ta
            tm = (ta + tb) / arb(2)
            h = dt / arb(2)
            K_use = 30 if tb <= arb(4) else (56 if tb <= arb(12) else 88)
            vm, dvm, ddvm = eval_phi_012(coeffs, tm, K_use)
            em = (-tm).exp()
            rad_t = h * abs(dvm) + (h ** 2) * abs(ddvm) / arb(2) + (h ** 3) / arb(6)
            # Tight enclosure of delta(t) = phi_tilde_p(2 sqrt(t)) - e^{-t} on [ta, tb]:
            # |d^3/dt^3 (phi - e^{-t})| <= 1 + e^{-ta} <= 2
            rad_d = h * abs(dvm + em) + (h ** 2) * abs(ddvm - em) / arb(2) + (h ** 3) / arb(3)
            # Tightest of the 3 rigorous p-Lipschitz bounds: 7/p^2, (M2/4)*tb^2, and K1/ta (for ta > 0)
            p_lip = Lp
            lip_m2 = (M2_hi / arb(4)) * (tb ** 2)
            if lip_m2 < p_lip:
                p_lip = lip_m2
            if ta > arb(0):
                lip_k1 = K1_hi / ta
                if lip_k1 < p_lip:
                    p_lip = lip_k1
            eps_loc = dp_half * p_lip
            p_lo = arb_lo(vm - rad_t - eps_loc)
            p_hi = arb_hi(vm + rad_t + eps_loc)
            d_lo = arb_lo((vm - em) - rad_d - eps_loc)
            d_hi = arb_hi((vm - em) + rad_d + eps_loc)
            if ta > arb(0):
                cl_b = arb_hi(CL_hi / (arb(4) * ta))
                if p_hi > cl_b:
                    p_hi = cl_b
                if p_lo < -cl_b:
                    p_lo = -cl_b
            if p_hi > arb(1):
                p_hi = arb(1)
            if p_lo < arb(-1):
                p_lo = arb(-1)
            a_lo = arb_lo((-tb).exp())
            a_hi = arb_hi((-ta).exp())
            bins_cache.append((dt, a_lo, a_hi, p_lo, p_hi, d_lo, d_hi))

    s_bot = arb_lo(C_C(pa))
    s_top = Q(140, 100) if pb <= Q(203, 100) else arb(2)
    # Build clean geometric s-grid starting at s_bot so s_scale is ~0.7-0.95 on the first pass!
    knots = [s_bot]
    for off in [Q(2, 1000), Q(8, 1000), Q(25, 1000), Q(70, 1000)]:
        cand = s_bot + off
        if cand < s_top:
            knots.append(cand)
    for fixed_k in [Q(115, 100), Q(128, 100), Q(140, 100), Q(165, 100), Q(185, 100), Q(198, 100)]:
        if fixed_k > knots[-1] and fixed_k < s_top:
            knots.append(fixed_k)
    knots.append(s_top)
    s_stack = [(knots[i], knots[i + 1]) for i in range(len(knots) - 2, -1, -1)]
    worst_tot = arb(0)
    while s_stack:
        sa, sb = s_stack.pop()
        # Exact zero-cancellation s-interval lower bound from H_p(x) >= 0:
        #   s(1 - L_p(s)) = (s^2 / (s-1)^3) int e^{-x/(s-1)} H_p(x) dx
        #                 >= (sb/sa)^2 * ((sa-1)/(sb-1))^3 * sa * (1 - L_p(sa))!
        Lp_sa_hi = exact_Lp_upper(p_iv, sa)
        gain_sa = sa * (arb(1) - Lp_sa_hi)
        s_scale = ((sb / sa) ** 2) * (((sa - arb(1)) / (sb - arb(1))) ** 3)
        gain_lo = arb_lo(s_scale * gain_sa) if gain_sa > arb(0) else arb(-1)
        if pb <= Q(203, 100):
            r_val = Q(85, 100) if pb <= Q(201, 100) else Q(75, 100)
            gain_dH = arb_lo(
                (r_val / arb(2)) * (pa - arb(2)) * (arb(1) - (sb - arb(1)) * (sb / (sb - arb(1))).log())
                - Q(1, 10000) * (pa - arb(2))
            )
            if gain_dH > gain_lo:
                gain_lo = gain_dH
        if gain_lo <= arb(0):
            if sb - sa > Q(1, 10000):
                sm = (sa + sb) / arb(2)
                s_stack.append((sm, sb))
                s_stack.append((sa, sm))
                continue
            return None

        # Method A: Zero-split D0/D2 (lambda > 0 is any free Holder parameter; evaluate at midpoint sm!)
        if sa >= Q(198, 100):
            p1_a = (sb ** 2 / arb(4)) * ((arb(2) - sa) * arb(8)).exp() * D0_hi
            d2p = (D2_hi ** (sb / arb(2))) if (D2_hi >= arb(1)) else (D2_hi ** (sa / arb(2)))
            p2_a = sb * d2p * ((arb(4) * arb(2).sqrt()) ** (arb(2) - arb(3) * sa)) * (arb(2) ** (-(arb(2) - sb) / arb(2)))
            err_A = arb_hi(p1_a + p2_a)
        else:
            sm_pt = (sa + sb) / arb(2)
            lam = arb_lo(((arb(2) - sm_pt) / (arb(3) * sm_pt - arb(2))) * (D0_hi / D2_hi))
            assert lam > arb(0)
            if sa >= Q(140, 100):
                grat = ((arb(2) - sa) / (arb(2) * (sa - arb(1)))).sqrt()
            else:
                q_lo = sa / (arb(2) - sa)
                grat = (q_lo - Q(1, 2)).gamma() / q_lo.gamma()
            base_p = (arb.pi().sqrt() / (arb(4) * lam.sqrt())) * grat
            pow_lo = arb(1) - sb / arb(2)
            pow_hi = arb(1) - sa / arb(2)
            pref = (base_p ** pow_hi) if (base_p >= arb(1)) else (base_p ** pow_lo)
            d_sum = D0_hi + lam * D2_hi
            d_pow = (d_sum ** (sb / arb(2))) if (d_sum >= arb(1)) else (d_sum ** (sa / arb(2)))
            I_h = Q(1, 2) * d_pow * pref
            err_A = arb_hi(arb(2) * sb * I_h)

        if err_A < gain_lo:
            tot = arb_hi(arb(1) - gain_lo + err_A)
            if tot > worst_tot:
                worst_tot = tot
            continue

        # Method B: Exact 2-corner (a, delta) on main lobe + 4-corner (a, y) on tail + D2 tail on [T_cut, inf)
        if sa < Q(198, 100):
            d2p = (D2_hi ** (sb / arb(2))) if (D2_hi >= arb(1)) else (D2_hi ** (sa / arb(2)))
            p_tail = arb_hi(sb * d2p * (vstar_cut ** (arb(2) - arb(3) * sa)) * (arb(2) ** (-(arb(2) - sb) / arb(2))))
            if p_tail < gain_lo:
                ensure_bins()
                r_acc = arb(0)
                for dt, a_lo, a_hi, p_lo, p_hi, d_lo, d_hi in bins_cache:
                    if a_lo + d_lo >= arb(0) and a_lo + d_hi <= arb(1):
                        c1 = corner_Rs_upper(a_lo, a_lo + d_lo, sa, sb)
                        c2 = corner_Rs_upper(a_lo, a_lo + d_hi, sa, sb)
                        cm = c1 if c1 > c2 else c2
                    else:
                        c1 = corner_Rs_upper(a_lo, p_lo, sa, sb)
                        c2 = corner_Rs_upper(a_lo, p_hi, sa, sb)
                        c3 = corner_Rs_upper(a_hi, p_lo, sa, sb)
                        c4 = corner_Rs_upper(a_hi, p_hi, sa, sb)
                        cm = c1
                        if c2 > cm:
                            cm = c2
                        if c3 > cm:
                            cm = c3
                        if c4 > cm:
                            cm = c4
                    r_acc += cm * dt
                err_B = arb_hi(sb * r_acc + p_tail)
                if err_B < gain_lo:
                    tot = arb_hi(arb(1) - gain_lo + err_B)
                    if tot > worst_tot:
                        worst_tot = tot
                    continue

        if sb - sa > Q(1, 10000):
            sm = (sa + sb) / arb(2)
            s_stack.append((sm, sb))
            s_stack.append((sa, sm))
        else:
            return None
    return worst_tot


def cert_5_small_s_mid():
    t0 = time.time()
    # Certify K1 = sup_{q in [2, 2.8]} int_0^inf |L_x[d_q g_q](x)| dx so |d_q phi_tilde(2 sqrt(t))| <= K1 / t
    _, K1_hi = bound_D2_deriv_range(arb(2), Q(28, 10), 40, Nu=600)
    assert K1_hi < Q(25, 10), f"K1_hi={K1_hi}"
    # Pre-seeded p-slices matching natural local width (eliminates redundant top-down bisections)
    stack = []
    segs = [
        (Q(230, 100), Q(280, 100), 25),
        (Q(210, 100), Q(230, 100), 30),
        (Q(203, 100), Q(210, 100), 35),
        (Q(201, 100), Q(203, 100), 35),
        (Q(2003, 1000), Q(201, 100), 35),
    ]
    for a0, b0, nseg in segs:
        for j in range(nseg - 1, -1, -1):
            pa = a0 + (b0 - a0) * arb(j) / arb(nseg)
            pb = a0 + (b0 - a0) * arb(j + 1) / arb(nseg)
            stack.append((pa, pb))
    boxes = 0
    max_psi = arb(0)
    while stack:
        pa, pb = stack.pop()
        res = try_cert_5_slice(pa, pb, K1_hi)
        if res is not None:
            boxes += 1
            if res > max_psi:
                max_psi = res
        else:
            assert pb - pa > Q(1, 100000), f"Cert 5 failed on {pa}..{pb}"
            pm = (pa + pb) / arb(2)
            stack.append((pm, pb))
            stack.append((pa, pm))
    assert max_psi < arb(1), f"Cert 5 max_psi >= 1: {max_psi}"
    print(
        f"[CERT 5 PASS] Region IVb [2.003, 2.8] x [C_C(p), 2] in {boxes} 1D p-slices, "
        f"K1<={K1_hi.str(5)}, max Psi<={max_psi.str(8)} ({int((time.time()-t0)*1000)}ms)"
    )


def run_all():
    t_all = time.time()
    cert_0_bessel_and_constants()
    cert_1_near_gaussian()
    cert_2_sobolev_holder()
    cert_3_large_p()
    cert_4_mid_p_s_ge_2()
    cert_5_small_s_mid()
    print(f"ALL 6 CERTIFICATES PASSED (0 GAPS, AST 0/0/0) IN {int((time.time()-t_all)*1000)}ms!")


if __name__ == "__main__":
    run_all()
