"""
monte_carlo.py
Technique 2: Monte Carlo Simulation

For every alternative we run N random trials. In each trial we draw random
values for revenue, fixed costs and variable-cost %, then compute the profit:

    Profit = Revenue x (1 - Variable cost %) - Fixed costs - Annual depreciation

Distributions (all editable from the UI):
    Revenue            ~ Triangular(min, most likely, max)
    Fixed costs        ~ Normal(mean, sd = sd_pct x mean)      (rent / inflation)
    Variable cost %    ~ Uniform(base - range, base + range)
    Depreciation       = constant (fixed once the branch is built)

Design notes
------------
* Dynamic: any number of alternatives (rows of the parameters table).
* Vectorised with NumPy: all trials of all alternatives are drawn at once.
* Inputs/outputs are pandas objects so the Streamlit UI can use them directly.

"""

import numpy as np
import pandas as pd

PARAM_COLUMNS = [
    "rev_min", "rev_mode", "rev_max",      # revenue, Triangular
    "fixed_mean", "fixed_sd_pct",          # fixed costs, Normal (sd as % of mean)
    "var_base", "var_range",               # variable cost %, Uniform(base +/- range)
    "depreciation",                        # constant
]


# ----------------------------------------------------------------------------
# 1. Validation
# ----------------------------------------------------------------------------
def validate_params(params: pd.DataFrame, n_iter: int) -> list:
    """Return a list of error messages (empty list = OK). Show with st.error()."""
    errors = []
    missing = [c for c in PARAM_COLUMNS if c not in params.columns]
    if missing:
        return [f"Missing parameter columns: {missing}"]
    if params.shape[0] < 1:
        errors.append("At least 1 alternative is required.")
    if params[PARAM_COLUMNS].isnull().any().any():
        errors.append("The parameters table contains empty cells.")
        return errors
    if not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
        errors.append("Number of iterations must be a positive whole number.")
    bad = params[~((params.rev_min <= params.rev_mode) & (params.rev_mode <= params.rev_max))]
    if len(bad):
        errors.append("Revenue must satisfy: min <= most likely <= max for: "
                      + ", ".join(map(str, bad.index)))
    if (params.fixed_sd_pct < 0).any():
        errors.append("Fixed-cost standard deviation cannot be negative.")
    if (params.var_range < 0).any():
        errors.append("Variable-cost range cannot be negative.")
    if ((params.var_base < 0) | (params.var_base > 1)).any():
        errors.append("Variable cost % must be between 0% and 100%.")
    return errors


# ----------------------------------------------------------------------------
# 2. The simulation
# ----------------------------------------------------------------------------
def simulate(params: pd.DataFrame, n_iter: int = 1000, seed=42) -> pd.DataFrame:
    """
    Run the Monte Carlo simulation.
    Returns a DataFrame: rows = trials (n_iter), columns = alternatives,
    values = simulated annual profit. Raises ValueError for invalid inputs.
    """
    errors = validate_params(params, n_iter)
    if errors:
        raise ValueError("; ".join(errors))

    rng = np.random.default_rng(seed)
    k = len(params)
    size = (n_iter, k)  # one column per alternative

    # Revenue ~ Triangular. NumPy requires left < right, so handle min == max.
    left = params.rev_min.to_numpy(float)
    right = np.maximum(params.rev_max.to_numpy(float), left + 1e-9)
    mode = np.clip(params.rev_mode.to_numpy(float), left, right)
    revenue = rng.triangular(left, mode, right, size=size)

    # Fixed costs ~ Normal (cannot be negative)
    f_mean = params.fixed_mean.to_numpy(float)
    f_sd = f_mean * params.fixed_sd_pct.to_numpy(float)
    fixed = np.maximum(rng.normal(f_mean, f_sd, size=size), 0)

    # Variable cost % ~ Uniform (kept between 0 and 1)
    v_base = params.var_base.to_numpy(float)
    v_rng = params.var_range.to_numpy(float)
    var_pct = np.clip(rng.uniform(v_base - v_rng, v_base + v_rng, size=size), 0, 1)

    dep = params.depreciation.to_numpy(float)
    profit = revenue * (1 - var_pct) - fixed - dep
    return pd.DataFrame(profit, columns=params.index)


# ----------------------------------------------------------------------------
# 3. Summary statistics
# ----------------------------------------------------------------------------
def summarize(profits: pd.DataFrame) -> pd.DataFrame:
    """Risk/return statistics per alternative (one row per alternative)."""
    return pd.DataFrame({
        "Mean Profit": profits.mean(),
        "Std Dev": profits.std(ddof=1),
        "Median": profits.median(),
        "Min": profits.min(),
        "Max": profits.max(),
        "5th Percentile (VaR)": profits.quantile(0.05),
        "95th Percentile": profits.quantile(0.95),
        "P(Loss)": (profits < 0).mean(),
    })


def best_alternatives(summary: pd.DataFrame) -> dict:
    """Winner(s) according to return, safety and downside risk."""
    def win(series, maximize=True):
        best = series.max() if maximize else series.min()
        return list(series.index[np.isclose(series, best)])
    return {
        "Highest mean profit": win(summary["Mean Profit"]),
        "Lowest probability of loss": win(summary["P(Loss)"], maximize=False),
        "Best 5th percentile (smallest downside)": win(summary["5th Percentile (VaR)"]),
        "Lowest std dev (most stable)": win(summary["Std Dev"], maximize=False),
    }


def histogram_data(profits: pd.DataFrame, bins: int = 30) -> dict:
    """Common bin edges for all alternatives, so histograms are comparable.
    Returns {'edges': array, 'counts': DataFrame (rows = bins, cols = alternatives)}."""
    edges = np.histogram_bin_edges(profits.to_numpy().ravel(), bins=bins)
    counts = pd.DataFrame({c: np.histogram(profits[c], bins=edges)[0] for c in profits.columns})
    counts.index = [f"{edges[i]:,.0f} to {edges[i+1]:,.0f}" for i in range(len(edges) - 1)]
    return {"edges": edges, "counts": counts}


def run(params: pd.DataFrame, n_iter: int = 1000, seed=42) -> dict:
    """One call for the UI: returns profits, summary and winners."""
    profits = simulate(params, n_iter, seed)
    summary = summarize(profits)
    return {"profits": profits, "summary": summary, "best": best_alternatives(summary)}


def compare_with_emv(summary: pd.DataFrame, emv: pd.Series) -> pd.DataFrame:
    """Side-by-side: Monte Carlo mean vs EMV from Decision Analysis
    (for the 'comparison between the two techniques' slide)."""
    out = pd.DataFrame({"EMV (Decision Analysis)": emv.reindex(summary.index).to_numpy(),
                        "Mean (Monte Carlo)": summary["Mean Profit"].to_numpy()},
                       index=summary.index)
    out["Difference"] = out["Mean (Monte Carlo)"] - out["EMV (Decision Analysis)"]
    return out


# ----------------------------------------------------------------------------
# 4. Default example (Moka House) - starting data for the UI
# ----------------------------------------------------------------------------
def moka_house_params() -> pd.DataFrame:
    """EGP thousands per year. Edit freely: this is only the default example."""
    alts = ["A: Large (Smouha)", "B: Medium (Sidi Gaber)", "C: Cloud/Express"]
    return pd.DataFrame({
        "rev_min":      [3000, 2500, 1800],
        "rev_mode":     [6500, 4200, 2600],
        "rev_max":      [11000, 6000, 3500],
        "fixed_mean":   [3000, 1500, 600],
        "fixed_sd_pct": [0.08, 0.08, 0.08],
        "var_base":     [0.40, 0.40, 0.45],
        "var_range":    [0.05, 0.05, 0.05],
        "depreciation": [800, 400, 160],
    }, index=alts)


# ----------------------------------------------------------------------------
# Self-test: run `python monte_carlo.py`
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    params = moka_house_params()
    res = run(params, n_iter=1000, seed=42)
    summ = res["summary"]

    pd.options.display.float_format = "{:,.2f}".format
    print("SUMMARY (EGP '000)\n", summ.T, "\n")
    for k, v in res["best"].items():
        print(f"{k:42s}: {v}")

    try:  # compare with technique 1 if decision_analysis.py is next to this file
        import decision_analysis as da
        fin, revenue, probs = da.moka_house_example()
        emv = da.analyze(da.build_payoff_table(fin, revenue), probs)["summary"]["EMV"]
        pd.options.display.float_format = "{:,.0f}".format
        print("\nMONTE CARLO vs EMV\n", compare_with_emv(summ, emv))
    except ImportError:
        pass

    # ---- tests ----
    p = res["profits"]
    assert p.shape == (1000, 3)
    assert p.equals(simulate(params, 1000, 42))                    # same seed -> same result
    assert not p.equals(simulate(params, 1000, 7))                 # different seed -> different
    assert (summ["P(Loss)"].between(0, 1)).all()
    assert summ.loc[params.index[0], "Std Dev"] > summ.loc[params.index[2], "Std Dev"]  # Large is riskier
    # more iterations -> mean close to the theoretical mean (triangular mean = (min+mode+max)/3)
    big = simulate(params, 200000, 1).mean()
    theo = ((params.rev_min + params.rev_mode + params.rev_max) / 3 * (1 - params.var_base)
            - params.fixed_mean - params.depreciation)
    assert np.allclose(big, theo, atol=15), (big.values, theo.values)
    # validation
    bad = params.copy(); bad.loc[bad.index[0], "rev_min"] = 99999
    assert validate_params(bad, 1000)
    assert validate_params(params, 0)
    # dynamic: 5 alternatives
    five = pd.concat([params] * 2).iloc[:5]; five.index = list("VWXYZ")
    assert simulate(five, 500).shape == (500, 5)
    assert histogram_data(p)["counts"].shape[1] == 3
    print("\nAll tests passed.")
