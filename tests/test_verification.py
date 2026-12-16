"""
Pytest verification suite (Layer 3) with AST (0,0,0) enforcement and
adversarial negative controls for:
  Sharp Dimension-Free Maximal Complex Hyperplane Sections of B_p^n(C).
"""

import ast
import pathlib
import sys

import mpmath as mp
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))

import verify_zero_float as vzf  # noqa: E402
import hp_check as hpc  # noqa: E402
from flint import arb  # noqa: E402


FORBIDDEN_FLOAT_MODULES = {
    "math",
    "cmath",
    "numpy",
    "scipy",
    "random",
    "statistics",
    "mpmath",
    "decimal",
}


def test_ast_zero_float_strict():
    """Enforce AST (0, 0, 0): 0 float literals, 0 float() calls, 0 float imports."""
    src_path = ROOT / "verify" / "verify_zero_float.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

    float_literals = []
    float_calls = []
    forbidden_imports = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals.append((node.lineno, node.value))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls.append(node.lineno)
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "float":
                float_calls.append(node.lineno)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_FLOAT_MODULES:
                    forbidden_imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in FORBIDDEN_FLOAT_MODULES:
                forbidden_imports.append((node.lineno, node.module))

    assert (len(float_literals), len(float_calls), len(forbidden_imports)) == (0, 0, 0), (
        f"AST (0,0,0) violation: literals={float_literals}, "
        f"float_calls={float_calls}, imports={forbidden_imports}"
    )


def test_arb_finite_guard_blocks_nan_and_inf():
    """Adversarial control: arb_hi / arb_lo must reject NaN and Inf immediately."""
    with pytest.raises(AssertionError):
        vzf.arb_hi(arb("nan"))
    with pytest.raises(AssertionError):
        vzf.arb_lo(arb("nan"))
    with pytest.raises(AssertionError):
        vzf.arb_hi(arb("inf"))
    with pytest.raises(AssertionError):
        vzf.arb_lo(arb("-inf"))


def test_fast_certificates_pass():
    """Verify fast FLINT-Arb certificates CERT 0, CERT 2, and CERT 3 directly."""
    vzf.cert_0_bessel_and_constants()
    vzf.cert_2_sobolev_holder()
    vzf.cert_3_large_p()


def test_negative_control_small_s_below_CC():
    """Adversarial control: for s < C_C(p), Psi_p(s) > 1 (Case 1 cutoff is essential)."""
    mp.mp.dps = 35
    p = mp.mpf(10)
    cc = hpc.C_C(p)
    s_bad = mp.mpf("1.1")
    assert s_bad < cc
    psi_val = hpc.psi_p_s(p, s_bad, t_max=14)
    assert psi_val > mp.mpf("1.05"), f"Expected Psi_10(1.1) > 1.05, got {psi_val}"


def test_negative_control_p_less_than_2():
    """Adversarial control: for p = 1.5 < 2, kappa_p > 2 and Psi_p(2) > 1 (p > 2 is essential)."""
    mp.mp.dps = 35
    p = mp.mpf("1.5")
    assert hpc.kappa_fn(p) > 2
    assert hpc.C_C(p) < 1
    psi2 = mp.power(2, 1 - mp.mpf(2) / p) / hpc.C_C(p)
    assert psi2 > mp.mpf("1.05"), f"Expected Psi_1.5(2) > 1.05, got {psi2}"


def test_negative_control_sharpness_perturbation():
    """Adversarial control: lowering C_C(4) = pi/2 by 1e-3 is violated by A_{n,4}(a^{(n)})."""
    mp.mp.dps = 40
    p = mp.mpf(4)
    cc = hpc.C_C(p)
    # Exact n = 400 diagonal slice A_{400,4}(a^{(400)}) > C_C(4) - 1e-3
    # Using main-lobe integral (positive for t <= 1.5, tail < 1e-100 for n = 400)
    n = 400
    a_n = cc * n * mp.quad(lambda t: hpc.phi_tilde_series(p, t) ** n, [0, 0.05, 0.2, 0.6, 1.5])
    assert a_n < cc
    assert a_n > cc - mp.mpf("1e-3"), f"Expected A_400,4 > C_C(4) - 1e-3, got gap {cc - a_n}"


def test_negative_control_two_coord_strictly_below_CC():
    """Verify A_{n,p}(a^{(2)}) = 2^{1-2/p} < C_C(p) strictly for finite p > 2, with equality at p = 2, inf."""
    mp.mp.dps = 40
    assert abs(mp.power(2, 1 - mp.mpf(2) / 2) - hpc.C_C(mp.mpf(2))) < mp.mpf("1e-35")
    assert abs(mp.mpf(2) - hpc.C_C(mp.inf)) < mp.mpf("1e-35")
    for p_str in ["2.1", "2.5", "3", "4", "10", "50"]:
        p = mp.mpf(p_str)
        gap = hpc.C_C(p) - mp.power(2, 1 - mp.mpf(2) / p)
        assert gap > 0, f"Expected strict gap at p={p_str}, got {gap}"


def test_negative_control_sobolev_boundary():
    """Adversarial control: Sobolev-Holder H(p, C_C(p)) > 1 at p = 2.5 < 2.8 (Region IVb is required)."""
    p = vzf.Q(25, 10)
    h_val = vzf.H_sobolev(p, vzf.C_C(p))
    assert vzf.arb_lo(h_val) > arb(1), f"Expected H(2.5, C_C(2.5)) > 1, got {h_val}"


def test_chebyshev_moment_upper_bound():
    """Verify mu_k(p) <= k! for all k <= 12 and p >= 2, and violated for p = 1.5 < 2."""
    mp.mp.dps = 35
    for p_val in [mp.mpf("2.01"), mp.mpf(3), mp.mpf(10)]:
        a = mp.mpf(2) / p_val
        ga = mp.gamma(a)
        rat = ga / mp.gamma(2 * a)
        for k in range(2, 13):
            muk = (mp.gamma((k + 1) * a) / ga) * (rat ** k)
            assert muk < mp.factorial(k)
    # Negative control: p = 1.5 violates mu_2 <= 2!
    a_bad = mp.mpf(2) / mp.mpf("1.5")
    mu2_bad = mp.gamma(3 * a_bad) * mp.gamma(a_bad) / (mp.gamma(2 * a_bad) ** 2)
    assert mu2_bad > 2
