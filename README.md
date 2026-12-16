# Sharp Dimension-Free Maximal Complex Hyperplane Sections of Complex $\ell_p^n$ Balls for All $p > 2$

**Author:** Lluis Eriksson  
**License:** MIT

## Main Results

For every $p \in (2, \infty]$, every integer $n \ge 2$, and every unit vector $a \in S_{\mathbb{C}}^{n-1}$, the normalized complex hyperplane section volume of the complex $\ell_p^n$ unit ball $B_p^n(\mathbb{C})$ satisfies
$$
A_{n,p}(a) := \frac{\operatorname{vol}_{2n-2}\!\bigl(B_p^n(\mathbb{C}) \cap a^\perp\bigr)}{\operatorname{vol}_{2n-2}\!\bigl(B_p^{n-1}(\mathbb{C})\bigr)} \le C_{\mathbb{C}}(p) := 2\,\frac{\Gamma(1 + 2/p)^2}{\Gamma(1 + 4/p)},
$$
with strict inequality $A_{n,p}(a) < C_{\mathbb{C}}(p)$ whenever $p \in (2,\infty)$ is finite, and asymptotic sharpness
$$
\lim_{n\to\infty} A_{n,p}\!\bigl(a^{(n)}\bigr) = C_{\mathbb{C}}(p), \qquad A_{n,p}\!\bigl(a^{(n)}\bigr) = C_{\mathbb{C}}(p)\left(1 - \frac{2 - \kappa_p}{2n} + O_p(n^{-2})\right),
$$
where $\kappa_p = \frac{\Gamma(6/p)\Gamma(2/p)}{\Gamma(4/p)^2} \in (\tfrac{4}{3}, 2)$ is strictly decreasing in $p$. Moreover, for every finite $p \in (2,\infty)$, the two-coordinate diagonal obeys the strict inequality $A_{n,p}(a^{(2)}) = 2^{1-2/p} < C_{\mathbb{C}}(p)$, proving that the complex polydisc $p = \infty$ (Oleszkiewicz and Pelczynski, 2000) is the unique exponent in $(2,\infty]$ at which $a^{(2)}$ attains the dimension-free supremum.

## Five-Layer Verification Suite

1. **`verify/verify_zero_float.py`** (Layer 1): Zero-float FLINT-Arb interval-arithmetic verification covering 100% of $\{(p,s) : p \in (2,\infty],\, s \ge C_{\mathbb{C}}(p)\}$ via Certificates 0 through 5 (zero gaps, AST `(0,0,0)` enforced: zero float literals, zero `float()` calls, zero floating-point imports).
2. **`verify/hp_check.py`** (Layer 2): Independent 50-digit `mpmath` verification of special values, digamma monotonicity series, Plancherel identities, Laplace convex-order identities, Sonine and Polya Bessel energies, asymptotic convergence, and multi-region checks (`HP_ALL_PASS`).
3. **`verify/check_constants.py`** (Layer 2b): Automated cross-check verifying every rational threshold and certified bound in `paper/main.tex` against `verify/verify_zero_float.py`, canonical author branding, and prose formatting.
4. **`tests/test_verification.py`** (Layer 3): `pytest -W error` suite enforcing AST `(0,0,0)` and testing adversarial negative controls (below-threshold $s < C_{\mathbb{C}}(p)$, $p < 2$, downward perturbation of $C_{\mathbb{C}}(p)$, Sobolev boundary failure at $p = 2.5$, and NaN/Inf rejection).
5. **`lean/ComplexLpSlicing.lean`** (Layer 4): Pure `Init`-only Lean 4.36.0 formalization (`-DwarningAsError=true`, zero `sorry`/`admit`/`native_decide`, axioms $\subseteq \{\text{propext}, \text{Quot.sound}\}$) machine-checking the Case 1 / Case 2 geometric dichotomy, gap-free coverage of $(2,\infty)\times[1,\infty)$ by the seven certified subregions, the Mill's ratio derivative numerator identity, Sobolev and Holder log-convexity, monotonicity numerators for $C_{\mathbb{C}}(p)$ and $\kappa_p$, and Sonine and Polya energy cancellation.

## Reproduction

```bash
python -m pip install python-flint mpmath pytest
python verify/verify_zero_float.py
python verify/hp_check.py
python verify/check_constants.py
pytest -W error -v tests/test_verification.py
cd lean && lake build
```

The compiled manuscript is in `paper/main.pdf` (source in `paper/main.tex`).
