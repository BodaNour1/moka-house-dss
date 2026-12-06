"""
decision_analysis.py
Technique 1: Decision Analysis under Uncertainty & Risk
Maximax, Maximin, Minimax Regret, Expected Monetary Value (EMV)

Design notes
------------
* Fully dynamic: any number of alternatives and scenarios (not fixed at 3x3).
* Inputs are plain pandas objects, so the Streamlit UI can pass the edited
  tables (st.data_editor) straight in:
      payoff : DataFrame  (rows = alternatives, columns = scenarios)
      probs  : Series     (index = scenarios, values sum to 1)
* Every function returns a DataFrame / Series / dict, so the UI developers can
  plot or display the result without extra work.
* Payoffs are "profit-like": higher is better.
"""

import numpy as np
import pandas as pd

TOL = 1e-6


# ----------------------------------------------------------------------------
# 1. Validation
# ----------------------------------------------------------------------------
def validate_inputs(payoff: pd.DataFrame, probs: pd.Series) -> list:
    """Return a list of human-readable error messages (empty list = inputs OK).
    The UI should show these with st.error() and stop."""
    errors = []
    if payoff.shape[0] < 2:
        errors.append("At least 2 alternatives are required.")
    if payoff.shape[1] < 2:
        errors.append("At least 2 scenarios are required.")
    if payoff.isnull().any().any():
        errors.append("The payoff table contains empty cells.")
    elif not np.issubdtype(payoff.to_numpy().dtype, np.number):
        errors.append("The payoff table must contain numbers only.")
    if list(probs.index) != list(payoff.columns):
        errors.append("Probabilities must be given for every scenario, in the same order.")
    else:
        if probs.isnull().any():
            errors.append("Some probabilities are empty.")
        elif (probs < 0).any():
            errors.append("Probabilities cannot be negative.")
        elif abs(probs.sum() - 1.0) > TOL:
            errors.append(f"Probabilities must sum to 100% (currently {probs.sum():.1%}).")
    return errors


# ----------------------------------------------------------------------------
# 2. Building the payoff table from financial assumptions
# ----------------------------------------------------------------------------
def build_payoff_table(fin: pd.DataFrame, revenue: pd.DataFrame) -> pd.DataFrame:
    """
    Profit = Revenue x (1 - variable cost %) - Fixed costs - Annual depreciation
    Depreciation = Initial investment / Life (years)

    fin     : index = alternatives, columns = ['investment', 'life_years',
              'fixed_costs', 'variable_cost_pct']   (variable_cost_pct as 0.40)
    revenue : index = alternatives, columns = scenarios (revenue per scenario)
    """
    depreciation = fin["investment"] / fin["life_years"]
    margin = 1 - fin["variable_cost_pct"]
    payoff = revenue.mul(margin, axis=0)
    payoff = payoff.sub(fin["fixed_costs"], axis=0).sub(depreciation, axis=0)
    return payoff


# ----------------------------------------------------------------------------
# 3. The decision criteria
# ----------------------------------------------------------------------------
def maximax(payoff: pd.DataFrame) -> pd.Series:
    """Optimistic: best possible payoff of each alternative."""
    return payoff.max(axis=1)


def maximin(payoff: pd.DataFrame) -> pd.Series:
    """Pessimistic: worst possible payoff of each alternative."""
    return payoff.min(axis=1)


def emv(payoff: pd.DataFrame, probs: pd.Series) -> pd.Series:
    """Expected Monetary Value = sum(probability x payoff)."""
    return payoff.mul(probs, axis=1).sum(axis=1)


def regret_table(payoff: pd.DataFrame) -> pd.DataFrame:
    """Regret = best payoff in the scenario (column max) - this payoff."""
    return payoff.max(axis=0) - payoff


def max_regret(payoff: pd.DataFrame) -> pd.Series:
    """Worst-case regret of each alternative (lower is better)."""
    return regret_table(payoff).max(axis=1)


def _winners(values: pd.Series, maximize: bool = True) -> list:
    """Names of the best alternative(s); more than one name means a tie."""
    best = values.max() if maximize else values.min()
    return list(values.index[np.isclose(values, best)])


# ----------------------------------------------------------------------------
# 4. One call that does everything (used by the UI)
# ----------------------------------------------------------------------------
def analyze(payoff: pd.DataFrame, probs: pd.Series) -> dict:
    """
    Returns a dict:
      'payoff'   : payoff table
      'regret'   : regret table
      'summary'  : DataFrame with Maximax, Maximin, EMV, Max Regret per alternative
      'best'     : {criterion: [winning alternative(s)]}
      'best_value': {criterion: value of the winner}
    Raises ValueError if the inputs are invalid.
    """
    errors = validate_inputs(payoff, probs)
    if errors:
        raise ValueError("; ".join(errors))

    summary = pd.DataFrame({
        "Maximax": maximax(payoff),
        "Maximin": maximin(payoff),
        "EMV": emv(payoff, probs),
        "Max Regret": max_regret(payoff),
    })
    best = {
        "Maximax": _winners(summary["Maximax"], True),
        "Maximin": _winners(summary["Maximin"], True),
        "EMV": _winners(summary["EMV"], True),
        "Minimax Regret": _winners(summary["Max Regret"], False),
    }
    best_value = {
        "Maximax": summary["Maximax"].max(),
        "Maximin": summary["Maximin"].max(),
        "EMV": summary["EMV"].max(),
        "Minimax Regret": summary["Max Regret"].min(),
    }
    return {"payoff": payoff, "regret": regret_table(payoff), "summary": summary,
            "best": best, "best_value": best_value}


# ----------------------------------------------------------------------------
# 5. Extra: payback period and sensitivity analysis
# ----------------------------------------------------------------------------
def payback_period(fin: pd.DataFrame, expected_profit: pd.Series) -> pd.Series:
    """
    Payback (years) = Initial investment / (Expected annual profit + Annual depreciation)
    Depreciation is added back because it is not a cash outflow.
    Returns NaN where the annual cash flow is <= 0 (investment never recovered).
    """
    depreciation = fin["investment"] / fin["life_years"]
    cash_flow = expected_profit + depreciation
    return (fin["investment"] / cash_flow).where(cash_flow > 0)


def sensitivity_emv(payoff: pd.DataFrame, probs: pd.Series, scenario: str,
                    steps: int = 101) -> pd.DataFrame:
    """
    Vary the probability of ONE scenario from 0% to 100%; the other scenarios
    keep their relative proportions. Returns EMV of every alternative for each
    value (use it for a line chart + a slider), plus the best alternative.
    """
    if scenario not in probs.index:
        raise ValueError(f"Unknown scenario: {scenario}")
    others = probs.drop(scenario)
    if others.sum() <= 0:
        raise ValueError("Other scenarios need a positive total probability.")
    rows = []
    for p in np.linspace(0, 1, steps):
        new = others / others.sum() * (1 - p)
        new[scenario] = p
        new = new[probs.index]
        e = emv(payoff, new)
        row = {f"P({scenario})": p, **e.to_dict(), "Best": _winners(e)[0]}
        rows.append(row)
    return pd.DataFrame(rows)


def breakpoints(sens: pd.DataFrame) -> list:
    """Probability values at which the best alternative changes."""
    col = sens.columns[0]
    changed = sens["Best"] != sens["Best"].shift()
    return [(round(r[col], 3), r["Best"]) for _, r in sens[changed].iloc[1:].iterrows()]


# ----------------------------------------------------------------------------
# 6. Default example (Moka House) - loaded in the UI as the starting data
# ----------------------------------------------------------------------------
def moka_house_example():
    """EGP thousands per year. Edit freely: this is only the default example."""
    alts = ["A: Large (Smouha)", "B: Medium (Sidi Gaber)", "C: Cloud/Express"]
    scen = ["High demand", "Moderate demand", "Low demand"]
    fin = pd.DataFrame({
        "investment": [4000, 2000, 800],
        "life_years": [5, 5, 5],
        "fixed_costs": [3000, 1500, 600],
        "variable_cost_pct": [0.40, 0.40, 0.45],
    }, index=alts)
    revenue = pd.DataFrame([[10000, 6500, 3500],
                            [5500, 4200, 3000],
                            [3200, 2600, 2000]], index=alts, columns=scen)
    probs = pd.Series([0.30, 0.50, 0.20], index=scen)
    return fin, revenue, probs


# ----------------------------------------------------------------------------
# Self-test: run `python decision_analysis.py`
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    fin, revenue, probs = moka_house_example()
    payoff = build_payoff_table(fin, revenue)
    res = analyze(payoff, probs)

    pd.options.display.float_format = "{:,.0f}".format
    print("PAYOFF TABLE\n", payoff, "\n")
    print("REGRET TABLE\n", res["regret"], "\n")
    print("SUMMARY\n", res["summary"], "\n")
    for k, v in res["best"].items():
        print(f"Best by {k:15s}: {v}  ({res['best_value'][k]:,.0f})")
    print("\nPayback (years):\n", payback_period(fin, res["summary"]["EMV"]).round(1))

    # Expected results from the project document
    names = list(payoff.index)
    assert payoff.round(6).values.tolist() == [[2200, 100, -1700], [1400, 620, -100], [1000, 670, 340]]
    assert np.allclose(res["summary"]["EMV"], [370, 710, 703])
    assert res["best"]["Maximax"] == [names[0]]
    assert res["best"]["Maximin"] == [names[2]]
    assert res["best"]["EMV"] == [names[1]]
    assert res["best"]["Minimax Regret"] == [names[1]]
    assert np.isclose(res["best_value"]["Minimax Regret"], 800)
    # validation works
    assert validate_inputs(payoff, pd.Series([0.5, 0.5, 0.5], index=probs.index))
    # dynamic: 4 alternatives x 2 scenarios
    p2 = pd.DataFrame([[10, -5], [4, 2], [6, 0], [1, 1]], columns=["Up", "Down"], index=list("WXYZ"))
    r2 = analyze(p2, pd.Series([0.6, 0.4], index=["Up", "Down"]))
    assert r2["best"]["EMV"] == ["W"] or r2["best"]["EMV"] == ["Y"]
    sens = sensitivity_emv(payoff, probs, "High demand")
    print("\nSensitivity - best alternative changes at:", breakpoints(sens))
    print("\nAll tests passed.")
