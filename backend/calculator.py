"""SymPy-powered Symbolic & Numerical Electronics Calculator with Textbook Formula Citations."""

from __future__ import annotations

import math
import re
from typing import Any

import sympy as sp

SI_MULTIPLIERS: dict[str, float] = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "m": 1e-3,
    "": 1.0,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
}

# Verified formula citations from the provided textbooks
FORMULA_CITATIONS = {
    "ohms_law": {
        "formula_name": "Ohm's Law & Resistor Power",
        "book": "DC Electrical Circuit Analysis (James M. Fiore)",
        "doc_id": "fiore_dc",
        "page": 79,
        "alt_ref": "Electronics Reference Pack, p. 1",
    },
    "series_resistors": {
        "formula_name": "Series Equivalent Resistance & KVL",
        "book": "DC Electrical Circuit Analysis (James M. Fiore)",
        "doc_id": "fiore_dc",
        "page": 82,
        "alt_ref": "Electronics Reference Pack, p. 2",
    },
    "parallel_resistors": {
        "formula_name": "Parallel Equivalent Resistance",
        "book": "DC Electrical Circuit Analysis (James M. Fiore)",
        "doc_id": "fiore_dc",
        "page": 115,
        "alt_ref": "Electronics Reference Pack, p. 2",
    },
    "voltage_divider": {
        "formula_name": "Voltage Divider Rule (Unloaded & Loaded)",
        "book": "DC Electrical Circuit Analysis (James M. Fiore)",
        "doc_id": "fiore_dc",
        "page": 83,
        "alt_ref": "Electronics Reference Pack, p. 2",
    },
    "rc_timing": {
        "formula_name": "RC Time Constant & Capacitor Transient",
        "book": "DC Electrical Circuit Analysis (James M. Fiore)",
        "doc_id": "fiore_dc",
        "page": 275,
        "alt_ref": "Electronics Reference Pack, p. 4",
    },
    "led_diode": {
        "formula_name": "Diode / LED Current-Limiting Resistor",
        "book": "Semiconductor Devices: Theory and Application (James M. Fiore)",
        "doc_id": "fiore_semi",
        "page": 39,
        "alt_ref": "Electronics Reference Pack, p. 5",
    },
    "op_amp": {
        "formula_name": "Ideal Op-Amp Inverting & Non-Inverting Gain",
        "book": "Electronics Reference Pack",
        "doc_id": "ref_pack",
        "page": 6,
        "alt_ref": "Ideal negative-feedback op-amp model",
    },
    "bjt_bias": {
        "formula_name": "BJT Current Gain & Voltage-Divider Bias",
        "book": "Semiconductor Devices: Theory and Application (James M. Fiore)",
        "doc_id": "fiore_semi",
        "page": 123,
        "alt_ref": "BJT DC Biasing",
    },
}


def format_eng(value: float, unit: str) -> str:
    """Format a scalar float into clean engineering notation (e.g. 6.00 mA, 2.00 kΩ)."""
    if abs(value) < 1e-15:
        return f"0 {unit}"
    abs_v = abs(value)
    prefixes = [
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "µ"),
        (1e-9, "n"),
        (1e-12, "p"),
    ]
    for scale, prefix in prefixes:
        if abs_v >= scale * 0.999:
            scaled = value / scale
            return f"{scaled:.4g} {prefix}{unit}".strip()
    return f"{value:.4e} {unit}"


def parse_si_number(num_str: str, prefix: str) -> float:
    val = float(num_str.replace(",", ""))
    return val * SI_MULTIPLIERS.get(prefix, 1.0)


def extract_quantities(text: str) -> dict[str, list[dict[str, Any]]]:
    """Extract electrical quantities with units from natural-language questions."""
    norm = (
        text.replace("Ω", "ohm")
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("ohms", "ohm")
    )
    found: dict[str, list[dict[str, Any]]] = {
        "V": [],
        "I": [],
        "R": [],
        "C": [],
        "P": [],
        "t": [],
        "beta": [],
    }

    # Voltage: 12 V, 0.7V, 200 mV
    for m in re.finditer(r"(-?\d[\d,]*(?:\.\d+)?)\s*(m|u|k)?(?:V|volt|volts)\b", norm, re.I):
        prefix = m.group(2) or ""
        if prefix.lower() == "m" and m.group(2) == "M":
            prefix = "M"
        found["V"].append({"value": parse_si_number(m.group(1), prefix), "raw": m.group(0)})

    # Current: 10 mA, 2 A, 50 uA
    for m in re.finditer(r"(-?\d[\d,]*(?:\.\d+)?)\s*(p|n|u|m|k)?(?:A|amp|amps|ampere|amperes)\b", norm, re.I):
        prefix = m.group(2) or ""
        found["I"].append({"value": parse_si_number(m.group(1), prefix), "raw": m.group(0)})

    # Resistance: 2 kΩ, 4.7 kohm, 330 ohm, 1 MΩ
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(m|k|M)?\s*(?:ohm)\b", norm, re.I):
        prefix = m.group(2) or ""
        found["R"].append({"value": parse_si_number(m.group(1), prefix), "raw": m.group(0)})

    # Capacitance: 100 uF, 10 nF, 470 pF
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(p|n|u|m)?(?:F|farad|farads)\b", norm, re.I):
        prefix = m.group(2) or ""
        found["C"].append({"value": parse_si_number(m.group(1), prefix), "raw": m.group(0)})

    # Time: 2 s, 500 ms, 10 us
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(u|m)?(?:s|sec|second|seconds)\b", norm):
        prefix = m.group(2) or ""
        found["t"].append({"value": parse_si_number(m.group(1), prefix), "raw": m.group(0)})

    # Power: 54 mW, 0.25 W
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(m|k)?(?:W|watt|watts)\b", norm, re.I):
        prefix = m.group(2) or ""
        found["P"].append({"value": parse_si_number(m.group(1), prefix), "raw": m.group(0)})

    # BJT Beta / hFE
    for m in re.finditer(r"(?:beta|β|hfe)\s*(?:=|of|is)?\s*(\d+(?:\.\d+)?)", norm, re.I):
        found["beta"].append({"value": float(m.group(1)), "raw": m.group(0)})

    return found


def solve_numerical_query(query: str) -> dict[str, Any] | None:
    """
    Detect if a user query asks a numerical electronics problem and solve it with SymPy.
    Returns structured symbolic derivation, numerical result, and textbook formula citation.
    """
    q = query.strip()
    low = q.lower()
    qty = extract_quantities(q)

    # 0. Explicit SymPy expression evaluation: e.g. "calc: ..." or "solve: ..."
    if low.startswith(("calc:", "sympy:", "solve:")):
        expr_str = q.split(":", 1)[1].strip()
        try:
            expr = sp.sympify(expr_str)
            val = float(expr.evalf())
            return {
                "detected": True,
                "problem_type": "Symbolic Expression (SymPy)",
                "latex_formula": sp.latex(expr),
                "steps": [
                    f"Parsed expression with SymPy: `{expr}`",
                    f"Evaluated exact numeric value: `{val:.6g}`",
                ],
                "results": [{"label": "Result", "value": f"{val:.6g}", "si_value": val}],
                "citation": None,
            }
        except Exception:
            pass

    # 1. RC Time Constant / Charging / Discharging
    if qty["R"] and qty["C"] and any(w in low for w in ["rc", "time constant", "tau", "τ", "charg", "discharg", "capacitor"]):
        R_val = qty["R"][0]["value"]
        C_val = qty["C"][0]["value"]
        R, C, t_sym, Vs = sp.symbols("R C t V_s", positive=True)
        tau_expr = R * C
        tau_val = float(tau_expr.subs({R: R_val, C: C_val}))

        steps = [
            f"Identify base-unit inputs: $R = {R_val:g}\\,\\Omega$, $C = {C_val:.4e}\\,\\text{{F}}$",
            f"Compute time constant via SymPy: $\\tau = R \\cdot C = {tau_val:.4g}\\,\\text{{s}}$",
        ]
        results = [{"label": "Time Constant (τ)", "value": format_eng(tau_val, "s"), "si_value": tau_val}]
        latex_formula = r"\tau = R \cdot C"

        if qty["V"] and qty["t"]:
            V_val = qty["V"][0]["value"]
            t_val = qty["t"][0]["value"]
            if "discharg" in low:
                vc_expr = Vs * sp.exp(-t_sym / tau_expr)
                vc_val = float(vc_expr.subs({Vs: V_val, R: R_val, C: C_val, t_sym: t_val}))
                latex_formula = r"V_C(t) = V_{initial} \cdot e^{-t/(R C)}"
                steps.append(
                    f"Substitute $V_{{initial}} = {V_val:g}\\,\\text{{V}}$ and $t = {t_val:g}\\,\\text{{s}}$: "
                    f"$V_C({t_val:g}) = {vc_val:.4f}\\,\\text{{V}}$"
                )
            else:
                vc_expr = Vs * (1 - sp.exp(-t_sym / tau_expr))
                vc_val = float(vc_expr.subs({Vs: V_val, R: R_val, C: C_val, t_sym: t_val}))
                latex_formula = r"V_C(t) = V_s \left(1 - e^{-t/(R C)}\right)"
                steps.append(
                    f"Substitute $V_s = {V_val:g}\\,\\text{{V}}$ and $t = {t_val:g}\\,\\text{{s}}$: "
                    f"$V_C({t_val:g}) = {vc_val:.4f}\\,\\text{{V}}$"
                )
            results.append({"label": f"Capacitor Voltage at t={format_eng(t_val, 's')}", "value": format_eng(vc_val, "V"), "si_value": vc_val})

        return {
            "detected": True,
            "problem_type": "RC Timing & Transient Response",
            "latex_formula": latex_formula,
            "steps": steps,
            "results": results,
            "citation": FORMULA_CITATIONS["rc_timing"],
        }

    # 2. LED / Diode Series Resistor
    if any(w in low for w in ["led", "diode", "forward voltage", "forward drop"]) and qty["V"]:
        Vs_val = qty["V"][0]["value"]
        Vf_val = qty["V"][1]["value"] if len(qty["V"]) >= 2 else (0.7 if "silicon" in low or "diode" in low else 2.0)
        Vs_s, Vf_s, I_s, R_s = sp.symbols("V_s V_f I R", positive=True)

        if qty["I"] and not qty["R"]:
            I_val = qty["I"][0]["value"]
            R_expr = (Vs_s - Vf_s) / I_s
            R_val = float(R_expr.subs({Vs_s: Vs_val, Vf_s: Vf_val, I_s: I_val}))
            P_val = (I_val ** 2) * R_val
            return {
                "detected": True,
                "problem_type": "LED / Diode Series Resistor Sizing",
                "latex_formula": r"R = \frac{V_s - V_f}{I}",
                "steps": [
                    f"Supply $V_s = {Vs_val:g}\\,\\text{{V}}$, forward drop $V_f = {Vf_val:g}\\,\\text{{V}}$, target current $I = {I_val:g}\\,\\text{{A}}$",
                    f"Solve with SymPy: $R = ({Vs_val:g} - {Vf_val:g}) / {I_val:g} = {R_val:.4g}\\,\\Omega$",
                    f"Resistor power dissipation: $P_R = I^2 R = {P_val:.4g}\\,\\text{{W}}$",
                ],
                "results": [
                    {"label": "Required Series Resistance (R)", "value": format_eng(R_val, "Ω"), "si_value": R_val},
                    {"label": "Resistor Power (P_R)", "value": format_eng(P_val, "W"), "si_value": P_val},
                ],
                "citation": FORMULA_CITATIONS["led_diode"],
            }
        if qty["R"]:
            R_val = qty["R"][0]["value"]
            I_expr = sp.Max(0, (Vs_s - Vf_s) / R_s)
            I_val = float(I_expr.subs({Vs_s: Vs_val, Vf_s: Vf_val, R_s: R_val}))
            P_val = (I_val ** 2) * R_val
            return {
                "detected": True,
                "problem_type": "Diode / LED Circuit Current",
                "latex_formula": r"I = \frac{V_s - V_f}{R}",
                "steps": [
                    f"Supply $V_s = {Vs_val:g}\\,\\text{{V}}$, forward drop $V_f = {Vf_val:g}\\,\\text{{V}}$, resistor $R = {R_val:g}\\,\\Omega$",
                    f"Solve with SymPy: $I = ({Vs_val:g} - {Vf_val:g}) / {R_val:g} = {I_val:.5g}\\,\\text{{A}}$",
                    f"Resistor power dissipation: $P_R = I^2 R = {P_val:.5g}\\,\\text{{W}}$",
                ],
                "results": [
                    {"label": "Diode / LED Current (I)", "value": format_eng(I_val, "A"), "si_value": I_val},
                    {"label": "Resistor Power (P_R)", "value": format_eng(P_val, "W"), "si_value": P_val},
                ],
                "citation": FORMULA_CITATIONS["led_diode"],
            }

    # 3. Op-Amp Gain & Output
    if any(w in low for w in ["op-amp", "op amp", "opamp", "inverting", "non-inverting", "noninverting"]) and len(qty["R"]) >= 2:
        # Look for named Rf / Rin / Rg or assume order
        rf_m = re.search(r"rf\s*=?\s*(\d+(?:\.\d+)?)\s*(k|M)?\s*(?:Ω|ohm)", low, re.I)
        rin_m = re.search(r"(?:rin|rg|r1)\s*=?\s*(\d+(?:\.\d+)?)\s*(k|M)?\s*(?:Ω|ohm)", low, re.I)
        if rf_m and rin_m:
            Rf_val = parse_si_number(rf_m.group(1), rf_m.group(2) or "")
            Rin_val = parse_si_number(rin_m.group(1), rin_m.group(2) or "")
        else:
            Rin_val = qty["R"][0]["value"]
            Rf_val = qty["R"][1]["value"]

        Rf_s, Rin_s, Vin_s = sp.symbols("R_f R_in V_in", positive=True)
        is_noninv = "non-invert" in low or "noninvert" in low
        if is_noninv:
            Av_expr = 1 + Rf_s / Rin_s
            Av_val = float(Av_expr.subs({Rf_s: Rf_val, Rin_s: Rin_val}))
            latex_f = r"A_v = 1 + \frac{R_f}{R_g}"
            mode_label = "Non-Inverting Op-Amp"
        else:
            Av_expr = -Rf_s / Rin_s
            Av_val = float(Av_expr.subs({Rf_s: Rf_val, Rin_s: Rin_val}))
            latex_f = r"A_v = -\frac{R_f}{R_{in}}"
            mode_label = "Inverting Op-Amp"

        steps = [
            f"Feedback $R_f = {format_eng(Rf_val, 'Ω')}$, input/ground resistor $R_1 = {format_eng(Rin_val, 'Ω')}$",
            f"SymPy ideal gain: $A_v = {Av_val:.4g}$",
        ]
        results = [{"label": "Voltage Gain (A_v)", "value": f"{Av_val:.4g} V/V", "si_value": Av_val}]
        if qty["V"]:
            Vin_val = qty["V"][0]["value"]
            Vout_val = Av_val * Vin_val
            steps.append(f"With $V_{{in}} = {Vin_val:g}\\,\\text{{V}}$: $V_{{out}} = A_v \\cdot V_{{in}} = {Vout_val:.4g}\\,\\text{{V}}$")
            results.append({"label": "Output Voltage (V_out)", "value": format_eng(Vout_val, "V"), "si_value": Vout_val})

        return {
            "detected": True,
            "problem_type": mode_label,
            "latex_formula": latex_f,
            "steps": steps,
            "results": results,
            "citation": FORMULA_CITATIONS["op_amp"],
        }

    # 4. Voltage Divider (Unloaded or Loaded)
    if any(w in low for w in ["divider", "voltage divider"]) and len(qty["R"]) >= 2 and qty["V"]:
        Vin_val = qty["V"][0]["value"]
        R1_val = qty["R"][0]["value"]
        R2_val = qty["R"][1]["value"]
        Vin_s, R1_s, R2_s, RL_s = sp.symbols("V_in R_1 R_2 R_L", positive=True)

        vout_unloaded_expr = Vin_s * R2_s / (R1_s + R2_s)
        vout_unloaded = float(vout_unloaded_expr.subs({Vin_s: Vin_val, R1_s: R1_val, R2_s: R2_val}))
        steps = [
            f"$V_{{in}} = {Vin_val:g}\\,\\text{{V}}$, $R_1 = {format_eng(R1_val, 'Ω')}$, $R_2 = {format_eng(R2_val, 'Ω')}$",
            f"Unloaded output via SymPy: $V_{{out}} = {Vin_val:g} \\cdot \\frac{{{R2_val:g}}}{{{R1_val:g} + {R2_val:g}}} = {vout_unloaded:.4g}\\,\\text{{V}}$",
        ]
        results = [{"label": "Unloaded V_out", "value": format_eng(vout_unloaded, "V"), "si_value": vout_unloaded}]
        latex_f = r"V_{out} = V_{in} \cdot \frac{R_2}{R_1 + R_2}"

        if len(qty["R"]) >= 3:
            RL_val = qty["R"][2]["value"]
            R2_eff_expr = (R2_s * RL_s) / (R2_s + RL_s)
            vout_loaded_expr = Vin_s * R2_eff_expr / (R1_s + R2_eff_expr)
            R2_eff = float(R2_eff_expr.subs({R2_s: R2_val, RL_s: RL_val}))
            vout_loaded = float(vout_loaded_expr.subs({Vin_s: Vin_val, R1_s: R1_val, R2_s: R2_val, RL_s: RL_val}))
            steps.append(f"With load $R_L = {format_eng(RL_val, 'Ω')}$: $R_2 \\parallel R_L = {format_eng(R2_eff, 'Ω')}$")
            steps.append(f"Loaded output: $V_{{out,loaded}} = {vout_loaded:.4g}\\,\\text{{V}}$")
            results.append({"label": "Loaded V_out", "value": format_eng(vout_loaded, "V"), "si_value": vout_loaded})
            latex_f = r"V_{out} = V_{in} \cdot \frac{R_2 \parallel R_L}{R_1 + (R_2 \parallel R_L)}"

        return {
            "detected": True,
            "problem_type": "Resistive Voltage Divider",
            "latex_formula": latex_f,
            "steps": steps,
            "results": results,
            "citation": FORMULA_CITATIONS["voltage_divider"],
        }

    # 5. Parallel Resistors
    if "parallel" in low and len(qty["R"]) >= 2:
        r_vals = [r["value"] for r in qty["R"]]
        inv_sum = sum(sp.Rational(1) / sp.nsimplify(v) for v in r_vals)
        req_val = float((1 / inv_sum).evalf())
        steps = [
            "Resistors in parallel: " + ", ".join(format_eng(v, "Ω") for v in r_vals),
            f"SymPy reciprocal sum: $R_{{eq}} = \\left(\\sum \\frac{{1}}{{R_i}}\\right)^{{-1}} = {format_eng(req_val, 'Ω')}$",
        ]
        results = [{"label": "Equivalent Resistance (R_eq)", "value": format_eng(req_val, "Ω"), "si_value": req_val}]
        if qty["V"]:
            V_val = qty["V"][0]["value"]
            I_tot = V_val / req_val
            steps.append(f"Total current at $V = {V_val:g}\\,\\text{{V}}$: $I_{{total}} = V / R_{{eq}} = {format_eng(I_tot, 'A')}$")
            results.append({"label": "Total Supply Current (I_total)", "value": format_eng(I_tot, "A"), "si_value": I_tot})
        return {
            "detected": True,
            "problem_type": "Parallel Resistor Network",
            "latex_formula": r"\frac{1}{R_{eq}} = \sum_{i=1}^{n} \frac{1}{R_i}",
            "steps": steps,
            "results": results,
            "citation": FORMULA_CITATIONS["parallel_resistors"],
        }

    # 6. Series Resistors
    if "series" in low and len(qty["R"]) >= 2:
        r_vals = [r["value"] for r in qty["R"]]
        req_val = float(sum(r_vals))
        steps = [
            "Resistors in series: " + ", ".join(format_eng(v, "Ω") for v in r_vals),
            f"SymPy sum: $R_{{eq}} = \\sum R_i = {format_eng(req_val, 'Ω')}$",
        ]
        results = [{"label": "Equivalent Resistance (R_eq)", "value": format_eng(req_val, "Ω"), "si_value": req_val}]
        if qty["V"]:
            V_val = qty["V"][0]["value"]
            I_val = V_val / req_val
            steps.append(f"Series current at $V = {V_val:g}\\,\\text{{V}}$: $I = V / R_{{eq}} = {format_eng(I_val, 'A')}$")
            results.append({"label": "Series Current (I)", "value": format_eng(I_val, "A"), "si_value": I_val})
        return {
            "detected": True,
            "problem_type": "Series Resistor Network",
            "latex_formula": r"R_{eq} = \sum_{i=1}^{n} R_i",
            "steps": steps,
            "results": results,
            "citation": FORMULA_CITATIONS["series_resistors"],
        }

    # 7. Ohm's Law & Power (any 2 of V, I, R, P)
    V_s, I_s, R_s, P_s = sp.symbols("V I R P", positive=True)
    if qty["V"] and qty["R"]:
        V_val, R_val = qty["V"][0]["value"], qty["R"][0]["value"]
        I_val = float((V_s / R_s).subs({V_s: V_val, R_s: R_val}))
        P_val = float((V_s ** 2 / R_s).subs({V_s: V_val, R_s: R_val}))
        return {
            "detected": True,
            "problem_type": "Ohm's Law & Power Dissipation",
            "latex_formula": r"I = \frac{V}{R}, \quad P = V \cdot I = \frac{V^2}{R}",
            "steps": [
                f"Base units: $V = {V_val:g}\\,\\text{{V}}$, $R = {R_val:g}\\,\\Omega$",
                f"Solve $V = I \\cdot R$ via SymPy: $I = {V_val:g} / {R_val:g} = {I_val:.5g}\\,\\text{{A}}$",
                f"Power dissipation: $P = V \\cdot I = {P_val:.5g}\\,\\text{{W}}$",
            ],
            "results": [
                {"label": "Current (I)", "value": format_eng(I_val, "A"), "si_value": I_val},
                {"label": "Power (P)", "value": format_eng(P_val, "W"), "si_value": P_val},
            ],
            "citation": FORMULA_CITATIONS["ohms_law"],
        }
    if qty["I"] and qty["R"]:
        I_val, R_val = qty["I"][0]["value"], qty["R"][0]["value"]
        V_val = float((I_s * R_s).subs({I_s: I_val, R_s: R_val}))
        P_val = float((I_s ** 2 * R_s).subs({I_s: I_val, R_s: R_val}))
        return {
            "detected": True,
            "problem_type": "Ohm's Law & Power Dissipation",
            "latex_formula": r"V = I \cdot R, \quad P = I^2 \cdot R",
            "steps": [
                f"Base units: $I = {I_val:g}\\,\\text{{A}}$, $R = {R_val:g}\\,\\Omega$",
                f"Solve via SymPy: $V = I \\cdot R = {V_val:.5g}\\,\\text{{V}}$",
                f"Power dissipation: $P = I^2 R = {P_val:.5g}\\,\\text{{W}}$",
            ],
            "results": [
                {"label": "Voltage Drop (V)", "value": format_eng(V_val, "V"), "si_value": V_val},
                {"label": "Power (P)", "value": format_eng(P_val, "W"), "si_value": P_val},
            ],
            "citation": FORMULA_CITATIONS["ohms_law"],
        }
    if qty["V"] and qty["I"]:
        V_val, I_val = qty["V"][0]["value"], qty["I"][0]["value"]
        if abs(I_val) > 1e-12:
            R_val = float((V_s / I_s).subs({V_s: V_val, I_s: I_val}))
            P_val = float((V_s * I_s).subs({V_s: V_val, I_s: I_val}))
            return {
                "detected": True,
                "problem_type": "Ohm's Law & Power",
                "latex_formula": r"R = \frac{V}{I}, \quad P = V \cdot I",
                "steps": [
                    f"Base units: $V = {V_val:g}\\,\\text{{V}}$, $I = {I_val:g}\\,\\text{{A}}$",
                    f"Resistance: $R = V / I = {format_eng(R_val, 'Ω')}$",
                    f"Power: $P = V \\cdot I = {format_eng(P_val, 'W')}$",
                ],
                "results": [
                    {"label": "Resistance (R)", "value": format_eng(R_val, "Ω"), "si_value": R_val},
                    {"label": "Power (P)", "value": format_eng(P_val, "W"), "si_value": P_val},
                ],
                "citation": FORMULA_CITATIONS["ohms_law"],
            }

    return None


def solve_circuit_lab(circuit_type: str, params: dict[str, float]) -> dict[str, Any]:
    """Interactive Circuit Workbench powered by SymPy + live waveform/sweep generation."""
    if circuit_type == "voltage_divider":
        vin = float(params.get("vin", 12.0))
        r1 = float(params.get("r1", 2000.0))
        r2 = float(params.get("r2", 4000.0))
        rl = float(params.get("rl", 0.0))  # 0 means unloaded

        V_in, R1, R2, RL = sp.symbols("V_in R_1 R_2 R_L", positive=True)
        v_unloaded = float((V_in * R2 / (R1 + R2)).subs({V_in: vin, R1: r1, R2: r2}))
        if rl > 0:
            r2_eff = (R2 * RL) / (R2 + RL)
            v_out = float((V_in * r2_eff / (R1 + r2_eff)).subs({V_in: vin, R1: r1, R2: r2, RL: rl}))
            r_tot = r1 + (r2 * rl) / (r2 + rl)
        else:
            v_out = v_unloaded
            r_tot = r1 + r2
        i_sup = vin / r_tot
        p_tot = vin * i_sup

        # Generate load sweep curve for interactive chart
        sweep = []
        for mult in [0.25, 0.5, 1, 2, 5, 10, 20]:
            rl_pt = r2 * mult
            r2_p = (r2 * rl_pt) / (r2 + rl_pt)
            sweep.append({"x": round(rl_pt, 1), "y": round(vin * r2_p / (r1 + r2_p), 3)})

        return {
            "circuit_type": circuit_type,
            "latex_formula": r"V_{out} = V_{in} \cdot \frac{R_2 \parallel R_L}{R_1 + (R_2 \parallel R_L)}" if rl > 0 else r"V_{out} = V_{in} \cdot \frac{R_2}{R_1 + R_2}",
            "results": [
                {"label": "Output Voltage (V_out)", "value": format_eng(v_out, "V")},
                {"label": "Unloaded V_out", "value": format_eng(v_unloaded, "V")},
                {"label": "Supply Current", "value": format_eng(i_sup, "A")},
                {"label": "Total Power", "value": format_eng(p_tot, "W")},
            ],
            "steps": [
                f"Inputs: $V_{{in}} = {vin:g}\\,\\text{{V}}$, $R_1 = {format_eng(r1, 'Ω')}$, $R_2 = {format_eng(r2, 'Ω')}$" + (f", $R_L = {format_eng(rl, 'Ω')}$" if rl > 0 else " (unloaded)"),
                f"SymPy Voltage Divider output: $V_{{out}} = {v_out:.4f}\\,\\text{{V}}$",
            ],
            "chart": {"title": "V_out vs Load Resistance R_L", "x_label": "R_L (Ω)", "y_label": "V_out (V)", "points": sweep},
            "citation": FORMULA_CITATIONS["voltage_divider"],
        }

    if circuit_type == "rc_timing":
        vs = float(params.get("vs", 5.0))
        r = float(params.get("r", 10000.0))
        c_uf = float(params.get("c_uf", 100.0))
        t_eval = float(params.get("t", 1.0))
        mode = str(params.get("mode", "charging"))
        c = c_uf * 1e-6

        R_s, C_s, t_s, Vs_s = sp.symbols("R C t V_s", positive=True)
        tau = float((R_s * C_s).subs({R_s: r, C_s: c}))
        if mode == "discharging":
            vc = float((Vs_s * sp.exp(-t_s / (R_s * C_s))).subs({Vs_s: vs, R_s: r, C_s: c, t_s: t_eval}))
            latex_f = r"V_C(t) = V_{0} \cdot e^{-t/(R C)}"
        else:
            vc = float((Vs_s * (1 - sp.exp(-t_s / (R_s * C_s)))).subs({Vs_s: vs, R_s: r, C_s: c, t_s: t_eval}))
            latex_f = r"V_C(t) = V_s \left(1 - e^{-t/(R C)}\right)"

        points = []
        t_max = max(5.0 * tau, 1e-6)
        for i in range(41):
            ti = t_max * i / 40.0
            vi = vs * math.exp(-ti / tau) if mode == "discharging" else vs * (1.0 - math.exp(-ti / tau))
            points.append({"x": round(ti, 4), "y": round(vi, 4)})

        return {
            "circuit_type": circuit_type,
            "latex_formula": latex_f,
            "results": [
                {"label": "Time Constant (τ = R·C)", "value": format_eng(tau, "s")},
                {"label": f"V_C at t={format_eng(t_eval, 's')}", "value": format_eng(vc, "V")},
                {"label": "5τ Settling Time", "value": format_eng(5 * tau, "s")},
            ],
            "steps": [
                f"$\\tau = {format_eng(r, 'Ω')} \\times {c_uf:g}\\,\\mu\\text{{F}} = {format_eng(tau, 's')}$",
                f"At $t = {t_eval:g}\\,\\text{{s}}$ ({t_eval/tau:.2f}$\\tau$): $V_C = {vc:.4f}\\,\\text{{V}}$",
            ],
            "chart": {"title": f"RC {mode.title()} Transient Curve (0 to 5τ)", "x_label": "Time (s)", "y_label": "V_C (V)", "points": points},
            "citation": FORMULA_CITATIONS["rc_timing"],
        }

    if circuit_type == "led_resistor":
        vs = float(params.get("vs", 5.0))
        vf = float(params.get("vf", 2.0))
        r = float(params.get("r", 330.0))
        Vs_s, Vf_s, R_s = sp.symbols("V_s V_f R", positive=True)
        i_led = max(0.0, float(((Vs_s - Vf_s) / R_s).subs({Vs_s: vs, Vf_s: vf, R_s: r})))
        p_r = (i_led ** 2) * r
        p_led = vf * i_led
        points = [{"x": round(rv, 0), "y": round(max(0.0, (vs - vf) / rv) * 1000.0, 2)} for rv in [100, 150, 220, 330, 470, 680, 1000]]
        return {
            "circuit_type": circuit_type,
            "latex_formula": r"I_{LED} = \frac{V_s - V_f}{R}, \quad P_R = I_{LED}^2 \cdot R",
            "results": [
                {"label": "LED Current (I_LED)", "value": format_eng(i_led, "A")},
                {"label": "Resistor Power (P_R)", "value": format_eng(p_r, "W")},
                {"label": "LED Power (P_LED)", "value": format_eng(p_led, "W")},
            ],
            "steps": [
                f"$I_{{LED}} = ({vs:g}\\,\\text{{V}} - {vf:g}\\,\\text{{V}}) / {r:g}\\,\\Omega = {format_eng(i_led, 'A')}$",
                f"Resistor dissipation: $P_R = I^2 R = {format_eng(p_r, 'W')}$",
            ],
            "chart": {"title": "LED Current vs Resistor Value", "x_label": "R (Ω)", "y_label": "I_LED (mA)", "points": points},
            "citation": FORMULA_CITATIONS["led_diode"],
        }

    if circuit_type == "op_amp":
        rf = float(params.get("rf", 47000.0))
        rin = float(params.get("rin", 10000.0))
        vin = float(params.get("vin", 0.5))
        vrail = float(params.get("vrail", 12.0))
        topology = str(params.get("topology", "non_inverting"))

        Rf_s, Rin_s = sp.symbols("R_f R_in", positive=True)
        if topology == "inverting":
            av = float((-Rf_s / Rin_s).subs({Rf_s: rf, Rin_s: rin}))
            latex_f = r"A_v = -\frac{R_f}{R_{in}}, \quad V_{out} = A_v \cdot V_{in}"
        else:
            av = float((1 + Rf_s / Rin_s).subs({Rf_s: rf, Rin_s: rin}))
            latex_f = r"A_v = 1 + \frac{R_f}{R_g}, \quad V_{out} = A_v \cdot V_{in}"

        vout_ideal = av * vin
        vout_clamped = max(-vrail, min(vrail, vout_ideal))
        saturated = abs(vout_ideal) > vrail
        points = []
        for idx in range(-10, 11):
            vi = (idx / 10.0) * 3.0
            vo = max(-vrail, min(vrail, av * vi))
            points.append({"x": round(vi, 2), "y": round(vo, 3)})

        return {
            "circuit_type": circuit_type,
            "latex_formula": latex_f,
            "results": [
                {"label": "Closed-Loop Gain (A_v)", "value": f"{av:.3g} V/V"},
                {"label": "Ideal V_out", "value": format_eng(vout_ideal, "V")},
                {"label": "Actual V_out (Rail-Limited)", "value": format_eng(vout_clamped, "V") + (" (SATURATED)" if saturated else "")},
            ],
            "steps": [
                f"Topology: {topology.replace('_', '-')}, $R_f = {format_eng(rf, 'Ω')}$, $R_{{in}}/R_g = {format_eng(rin, 'Ω')}$",
                f"SymPy Gain $A_v = {av:.4g}$; $V_{{out,ideal}} = {vout_ideal:.4f}\\,\\text{{V}}$ (Rails: $\\pm {vrail:g}\\,\\text{{V}}$)",
            ],
            "chart": {"title": "Transfer Curve V_out vs V_in (with Rail Clipping)", "x_label": "V_in (V)", "y_label": "V_out (V)", "points": points},
            "citation": FORMULA_CITATIONS["op_amp"],
        }

    # BJT Voltage-Divider Bias
    vcc = float(params.get("vcc", 15.0))
    r1 = float(params.get("r1", 10000.0))
    r2 = float(params.get("r2", 4700.0))
    rc = float(params.get("rc", 2200.0))
    re_val = float(params.get("re", 1000.0))
    beta = float(params.get("beta", 100.0))

    vb = vcc * r2 / (r1 + r2)
    ve = max(0.0, vb - 0.7)
    ic = ve / re_val
    vc = vcc - ic * rc
    vce = max(0.0, vc - ve)
    points = [{"x": round(b, 0), "y": round((ve / re_val) * 1000.0, 2)} for b in [50, 100, 150, 200, 250, 300]]
    return {
        "circuit_type": "bjt_bias",
        "latex_formula": r"V_B \approx V_{CC}\frac{R_2}{R_1+R_2}, \quad I_C \approx \frac{V_B - 0.7\text{ V}}{R_E}, \quad V_{CE} = V_{CC} - I_C(R_C + R_E)",
        "results": [
            {"label": "Base Voltage (V_B)", "value": format_eng(vb, "V")},
            {"label": "Emitter Voltage (V_E)", "value": format_eng(ve, "V")},
            {"label": "Collector Current (I_C)", "value": format_eng(ic, "A")},
            {"label": "V_CE (Q-Point)", "value": format_eng(vce, "V")},
        ],
        "steps": [
            f"Stiff divider approximation: $V_B = {vcc:g} \\cdot {r2:g} / ({r1:g}+{r2:g}) = {vb:.3f}\\,\\text{{V}}$",
            f"$V_E = V_B - 0.7\\,\\text{{V}} = {ve:.3f}\\,\\text{{V}}$; $I_C \\approx V_E / R_E = {format_eng(ic, 'A')}$",
            f"$V_{{CE}} = V_{{CC}} - I_C(R_C + R_E) = {vce:.3f}\\,\\text{{V}}$ (Active region if $V_{{CE}} > 0.2\\,\\text{{V}}$)",
        ],
        "chart": {"title": "Collector Current Q-Point Stability vs Beta", "x_label": "Beta (β)", "y_label": "I_C (mA)", "points": points},
        "citation": FORMULA_CITATIONS["bjt_bias"],
    }
