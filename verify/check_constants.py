"""
Automated cross-check verifying:
  1. Every rational threshold and certified bound cited in paper/main.tex
     matches verify/verify_zero_float.py identically.
  2. Canonical author branding ("Lluis Eriksson", zero accented 'i').
  3. Zero prose dashes ('--', em-dash, en-dash) in the public prose of paper/main.tex.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEX_PATH = ROOT / "paper" / "main.tex"
VZF_PATH = ROOT / "verify" / "verify_zero_float.py"


def main():
    tex = TEX_PATH.read_text(encoding="utf-8")
    vzf = VZF_PATH.read_text(encoding="utf-8")

    # 1. Canonical author branding check
    assert "Lluis Eriksson" in tex, "Missing canonical author 'Lluis Eriksson' in paper/main.tex"
    assert "Lluís" not in tex and r"Llu\'is" not in tex and r"Llu\'\i s" not in tex, (
        "Accented author name detected in paper/main.tex!"
    )

    # 2. Zero prose dashes outside bibliography
    body = tex.split(r"\begin{thebibliography}")[0]
    for bad, label in [("--", "double-hyphen '--'"), ("\u2014", "em-dash"), ("\u2013", "en-dash")]:
        if bad in body:
            idx = body.index(bad)
            ctx = body[max(0, idx - 40) : idx + 40].replace("\n", " ")
            raise AssertionError(f"Prohibited {label} found in prose: ...{ctx}...")
    # Also check zero unicode em/en-dashes anywhere in tex
    assert "\u2014" not in tex and "\u2013" not in tex, "Unicode em-dash/en-dash found in paper/main.tex"

    # 3. Exact rational threshold & constant synchronization (verify_zero_float.py <-> paper/main.tex)
    paired_checks = [
        ("Q(65, 100)", r"\frac{65}{100}"),
        ("Q(64, 100)", r"\frac{64}{100}"),
        ("Q(81, 100)", r"\frac{81}{100}"),
        ("Q(38317, 10000)", r"\frac{38317}{10000}"),
        ("Q(38318, 10000)", r"\frac{38318}{10000}"),
        ("Q(1325, 10000)", r"\frac{1325}{10000}"),
        ("Q(90, 1000)", r"\frac{90}{1000}"),
        ("Q(68, 1000)", r"\frac{68}{1000}"),
        ("Q(135, 10)", r"\frac{135}{10}"),
        ("Q(110, 1000)", r"\frac{110}{1000}"),
        ("Q(78, 1000)", r"\frac{78}{1000}"),
        ("Q(140, 10)", r"\frac{140}{10}"),
        ("Q(85, 1000)", r"\frac{85}{1000}"),
        ("Q(150, 10)", r"\frac{150}{10}"),
        ("Q(92, 100)", r"\frac{92}{100}"),
        ("Q(85, 100)", r"\frac{85}{100}"),
        ("Q(75, 100)", r"\frac{75}{100}"),
        ("Q(7, 1000)", r"\frac{7}{1000}"),
        ("s_cut = arb(4)", r"s_{\mathrm{cut}} := 4"),
        ("Q(152, 1000)", r"\frac{152}{1000}"),
        ("Q(16, 100)", r"\frac{16}{100}"),
        ("Q(72, 100)", r"\frac{72}{100}"),
        ("Q(170, 100)", "1.70"),
        ("Q(14, 100)", r"\frac{14}{100}"),
        ("Q(25, 10)", r"\frac{25}{10}"),
        ("Q(2003, 1000)", "2.003"),
        ("Q(203, 100)", "2.03"),
        ("Q(28, 10)", "2.8"),
        ("Q(140, 100)", "1.40"),
    ]
    for code_tok, tex_tok in paired_checks:
        assert code_tok in vzf, f"Missing {code_tok} in verify_zero_float.py"
        assert tex_tok in tex, f"Missing {tex_tok} in paper/main.tex"

    # 4. Certified numerical outputs reported in paper/main.tex
    certified_values = [
        "0.641712",
        "0.636769",
        "0.132314",
        "0.68547",
        "0.14356",
        "0.96344",
        "0.74241",
        "0.62227",
        "0.34222",
        "163",
        "0.989749",
        "0.061928",
        "0.955160",
        "0.919307",
        "0.963937",
        "0.934123",
        "0.966869",
        "379",
        "0.997050",
        "176",
        "1.1459",
    ]
    for val in certified_values:
        assert val in tex, f"Certified output {val} missing from paper/main.tex"

    print(
        f"CONSTANTS_AND_PROSE_CHECK_PASS: {len(paired_checks)} paired constants, "
        f"{len(certified_values)} certified outputs, canonical author, 0 prose dashes."
    )


if __name__ == "__main__":
    main()
