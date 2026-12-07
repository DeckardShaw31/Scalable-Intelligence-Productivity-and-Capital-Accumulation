"""Check the Cobb--Douglas case of the integrated model (Remark on sigma = 1).

Run from the repository root: python scripts/cobb_douglas_escape.py

With sigma = 1 the cognition aggregate is N = L_Y^omega M^(1 - omega).  The
remark in Section 4.3 states that, with fixed saving and allocations,

  * capability escapes in finite time if q_hat < lambda + phi / omega - 1;
  * otherwise capability growth converges to
        g_A = phi * n / (1 + q_hat - lambda - phi / omega).

The script integrates the full system, in logarithms, for the two research
specifications of Section 4.5 and several congestion exponents on both sides of
the threshold, including values within 0.03 of it.  Escape is detected as the
capability growth rate exceeding 200 percent a year; a path without escape is
followed to year 8,000 and its growth rate is compared with the formula.

Outputs are written to data/cobb_douglas_summary.csv.  They are synthetic model
outputs, not forecasts.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from simulate_regimes import COMMON, SCENARIOS


ROOT = Path(__file__).resolve().parents[1]
HORIZON = 8000.0
ESCAPE_GROWTH = 2.0      # g_A above this (per year) is treated as escape
REL_TOL = 1e-3           # tolerance for the limiting growth rate

RESEARCH = {
    "weak feedback": SCENARIOS["Substitution ($\\sigma=2$)"],
    "strong feedback": SCENARIOS["Strong feedback + congestion"],
}
CONGESTION = {
    "weak feedback": (1.0, 0.0),
    "strong feedback": (1.0, 0.85, 0.80, 0.75, 0.70, 0.50),
}


def q_hat(par):
    return par["q"] if par["zeta"] > 0 else 0.0


def threshold(par):
    return par["lam"] + par["phi"] / par["omega"] - 1.0


def predicted_growth(par):
    denom = 1.0 + q_hat(par) - par["lam"] - par["phi"] / par["omega"]
    return par["phi"] * par["n"] / denom if denom > 0 else None


def growth_rates(t, z, par):
    """Growth rates of K, X and A for sigma = 1, computed in logarithms."""
    lk, lx, la = z
    l_labor = par["n"] * t
    l_cognition = (par["omega"] * (np.log(1.0 - par["ell_r"]) + l_labor)
                   + (1.0 - par["omega"]) * (la + np.log(1.0 - par["u_r"]) + lx))
    l_output = par["alpha"] * lk + (1.0 - par["alpha"]) * l_cognition
    g_k = par["s_k"] * np.exp(l_output - lk) - par["delta_k"]
    g_x = par["s_x"] * np.exp(l_output - lx) - par["delta_x"]
    l_research = np.logaddexp(np.log(par["ell_r"]) + l_labor,
                              np.log(par["xi"] * par["u_r"]) + la + lx)
    l_congestion = (np.logaddexp(0.0, np.log(par["zeta"]) + par["q"] * la)
                    if par["zeta"] > 0 else 0.0)
    g_a = np.exp(np.log(par["chi"]) + (par["lam"] - 1.0) * la
                 + par["phi"] * l_research - l_congestion)
    return np.array([g_k, g_x, g_a])


def escape_event(t, z, par):
    return growth_rates(t, z, par)[2] - ESCAPE_GROWTH


escape_event.terminal = True


def run_case(name, q):
    par = {**COMMON, **RESEARCH[name], "sigma": 1.0, "q": q}
    sol = solve_ivp(growth_rates, (0.0, HORIZON), [np.log(4.0), 0.0, 0.0],
                    args=(par,), events=escape_event, method="LSODA",
                    rtol=1e-9, atol=1e-11)
    if sol.status < 0:
        raise RuntimeError(f"integration failed for {name}, q={q}: {sol.message}")
    thr = threshold(par)
    predicted = predicted_growth(par)
    escaped = sol.t_events[0].size > 0
    row = dict(research=name, q=q, threshold=thr, predicted_escape=q_hat(par) < thr,
               escaped=escaped, escape_year="", g_a_final="", g_a_predicted="")
    if escaped:
        row["escape_year"] = sol.t_events[0][0]
    else:
        g_a = growth_rates(sol.t[-1], sol.y[:, -1], par)[2]
        row.update(g_a_final=g_a, g_a_predicted=predicted)
        if predicted is None or abs(g_a / predicted - 1.0) > REL_TOL:
            raise AssertionError(f"{name}, q={q}: g_A={g_a} vs predicted {predicted}")
    if escaped != row["predicted_escape"]:
        raise AssertionError(f"{name}, q={q}: escape={escaped}, predicted {row['predicted_escape']}")
    return row


def main():
    rows = [run_case(name, q) for name, qs in CONGESTION.items() for q in qs]
    for r in rows:
        if r["escaped"]:
            detail = f"escape near year {r['escape_year']:.1f}"
        else:
            detail = f"g_A={r['g_a_final']:.5f} (predicted {r['g_a_predicted']:.5f})"
        print(f"{r['research']:16s} q={r['q']:4.2f} threshold={r['threshold']:6.3f}  {detail}")
    out = ROOT / "data" / "cobb_douglas_summary.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"All {len(rows)} cases match the remark. Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
