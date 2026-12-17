"""Study 1 - Customer investment and lifecycle savings.

Question: under which combinations of component price, service-life improvement and
replacement costs does adopting a Vibenite component give the customer positive savings?

Model (per installed component position, normalised money, P0 = 100):

    C_k = (12 / L_k) * (P_k + M_k + D_k)            annual replacement expenditure (report eq. 2)
    A   = C_0 - C_1                                 annual saving
    NPV = -K + sum_{t=1..T} A / (1 + r)^t           discounted annual cash-flow model

L is the REPLACEMENT interval in months, P the component price, M the maintenance and
installation cost per replacement and D the INCREMENTAL production loss per replacement.
Maintenance duration and spare-part delivery time are not converted into D.

All inputs are illustrative scenario assumptions (see assumptions.py). The price and
lifetime multipliers of the two marked cases are the illustrative cases of report
Table 6, not measured Vibenite values.

Run:  python customer_lifecycle_economics.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import assumptions as A
import plotstyle as S
from plotstyle import plt

# Output folders: raw data (CSV/JSON) and figures are written next to this script.
BASE = Path(__file__).resolve().parent
OUT = BASE / "results" / "study1_customer_lifecycle"
DATA = OUT / "data"
FIG = OUT / "figures"

# Inputs. Every value is read from assumptions.py; nothing is set here.
# *_LIST are the swept scenario values, *_REF the reference scenario used in single-scenario figures.
P0 = A.v(A.COMMON, "P0")
T = A.v(A.STUDY1, "horizon_years")
L0_LIST = A.v(A.COMMON, "baseline_life_months")
L0_REF = A.v(A.COMMON, "baseline_life_reference")
M_LIST = A.v(A.STUDY1, "maintenance_cost_per_replacement")
D_LIST = A.v(A.STUDY1, "production_loss_per_replacement")
K_LIST = A.v(A.STUDY1, "qualification_investment")
R_LIST = A.v(A.STUDY1, "discount_rates")
M_REF = A.v(A.STUDY1, "ref_maintenance")
K_REF = A.v(A.STUDY1, "ref_investment")
R_REF = A.v(A.STUDY1, "ref_discount_rate")
# The two illustrative cases of report Table 6: (label, price multiplier, life multiplier).
CASES = {k: (A.CASES[k]["label"], A.CASES[k]["price_multiplier"]["value"], A.CASES[k]["life_multiplier"]["value"])
         for k in ("pump", "valve")}
CASE_COLOR = {"pump": S.BLUE, "valve": S.ORANGE}
CASE_MARKER = {"pump": "o", "valve": "s"}


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def annual_cost(L, P, M, D):
    """Annual replacement expenditure per component position, C = (12/L)(P + M + D)."""
    return 12.0 / np.asarray(L, dtype=float) * (P + M + D)


def annual_saving(price_mult, life_mult, L0, M, D, M1=None, D1=None):
    """A = C0 - C1. Per-event M and D are unchanged for the alternative unless M1/D1 are given."""
    M1 = M if M1 is None else M1
    D1 = D if D1 is None else D1
    return annual_cost(L0, P0, M, D) - annual_cost(L0 * np.asarray(life_mult, dtype=float),
                                                   P0 * np.asarray(price_mult, dtype=float), M1, D1)


def annuity_factor(r, years=T):
    """Sum of 1/(1+r)^t for t = 1..years; equals years when r = 0. Savings are booked at year ends."""
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r == 0, float(years), (1 - (1 + r) ** (-years)) / np.where(r == 0, 1, r))


def npv(saving, K, r, years=T):
    """Net present value per component position: -K today plus a constant annual saving for `years` years."""
    return -np.asarray(K, dtype=float) + np.asarray(saving, dtype=float) * annuity_factor(r, years)


def cumulative_discounted(saving, K, r, years=T):
    """Cumulative discounted position at the end of years 0..T (year 0 = -K). Shape (..., T+1)."""
    saving, K, r = np.broadcast_arrays(np.asarray(saving, float), np.asarray(K, float), np.asarray(r, float))
    t = np.arange(1, years + 1)
    flows = saving[..., None] / (1 + r[..., None]) ** t
    return np.concatenate([-K[..., None], -K[..., None] + np.cumsum(flows, axis=-1)], axis=-1)


def discounted_payback(saving, K, r, years=T):
    """Discounted payback period in years, NaN if K is not recovered within the horizon.

    Savings are booked at year ends; within the recovery year the position is linearly
    interpolated (savings assumed to accrue evenly through that year). K = 0 with a
    non-negative saving gives 0; K = 0 with a negative saving gives NaN.
    """
    cum = cumulative_discounted(saving, K, r, years)
    recovered = cum >= 0
    any_rec = recovered.any(axis=-1)
    first = recovered.argmax(axis=-1)  # first index with cum >= 0
    prev = np.take_along_axis(cum, np.clip(first - 1, 0, None)[..., None], axis=-1)[..., 0]
    cur = np.take_along_axis(cum, first[..., None], axis=-1)[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(cur > prev, -prev / (cur - prev), 0.0)
    pb = np.where(first == 0, 0.0, first - 1 + frac)
    saving_b = np.broadcast_to(np.asarray(saving, float), any_rec.shape)
    return np.where(any_rec & ~((first == 0) & (saving_b < 0)), pb, np.nan)


def breakeven_price_multiplier(life_mult, L0, M, D, K, r, years=T):
    """Closed-form zero-NPV boundary: the highest price multiplier with NPV >= 0."""
    S0 = P0 + M + D
    return (np.asarray(life_mult, float) * (S0 - K * L0 / (12.0 * annuity_factor(r, years))) - M - D) / P0


def discrete_event_npv(price_mult, life_mult, L0, M, D, K, r, years=T, residual_credit=False):
    """Discrete replacement-event model used only as a cross-check.

    Both options are installed at t = 0 (a replacement is due) and replaced every L
    months; each replacement costs P + M + D at the moment it happens and is discounted
    with (1 + r)^(t/12). With residual_credit the unused share of the last component's
    price is credited at the horizon.
    """
    def pv(L, P):
        times = np.arange(0.0, years * 12.0 - 1e-9, L)
        cost = ((P + M + D) / (1 + r) ** (times / 12.0)).sum()
        if residual_credit:
            unused = (times[-1] + L - years * 12.0) / L
            cost -= P * unused / (1 + r) ** years
        return cost

    return pv(L0, P0) - pv(L0 * life_mult, P0 * price_mult) - K


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validate() -> pd.DataFrame:
    """Analytical test cases with known answers. The script stops if one fails; results go to validation_tests.csv."""
    rows = []

    def check(name, expected, obtained, tol=1e-9):
        ok = bool(np.allclose(obtained, expected, atol=tol, rtol=0, equal_nan=True))
        rows.append({"test": name, "expected": np.round(np.atleast_1d(np.asarray(expected, float)), 6).tolist(),
                     "obtained": np.round(np.atleast_1d(np.asarray(obtained, float)), 6).tolist(), "passed": ok})
        assert ok, f"validation failed: {name}: expected {expected}, obtained {obtained}"

    # report Table 6: part expenditure saving with M = D = 0
    for key, exp in (("pump", 100 * (1 - 1.30 / 1.50)), ("valve", 25.0)):
        _, p, m = CASES[key]
        check(f"{key}: annual part-expenditure saving in % (M = D = 0)", exp,
              100 * annual_saving(p, m, 6.0, 0, 0) / annual_cost(6.0, P0, 0, 0))
    check("pump saving equals 13.333 %", 13.333333, 100 * annual_saving(1.3, 1.5, 6.0, 0, 0) / annual_cost(6.0, P0, 0, 0), 1e-6)
    # report Table D.1 (annualised component expenditure as % of baseline)
    lm = np.array([1, 1.5, 2, 2.5, 3, 4])[:, None]
    pm = np.array([1, 1.5, 2])[None, :]
    table_d1 = np.array([[100, 150, 200], [66.6667, 100, 133.3333], [50, 75, 100], [40, 60, 80],
                         [33.3333, 50, 66.6667], [25, 37.5, 50]])
    check("report Table D.1 reproduced", table_d1, 100 * annual_cost(12 * lm, P0 * pm, 0, 0) / annual_cost(12, P0, 0, 0), 1e-3)
    check("C = (12/L)(P+M+D): L=6, P=100, M=25, D=50", 350.0, annual_cost(6, 100, 25, 50))
    check("price multiplier = life multiplier gives zero saving when M = D = 0", 0.0, annual_saving(2.0, 2.0, 6.0, 0, 0))
    check("annuity factor r = 0", 5.0, annuity_factor(0.0))
    check("annuity factor r = 10 %", sum(1 / 1.1 ** t for t in range(1, 6)), annuity_factor(0.10))
    check("NPV closed form vs explicit sum", -50 + sum(40 / 1.05 ** t for t in range(1, 6)), npv(40, 50, 0.05))
    check("cumulative discounted, last year equals NPV", npv(40, 50, 0.05), cumulative_discounted(40, 50, 0.05)[-1])
    check("payback, r = 0: K / A", 100 / 40, discounted_payback(40, 100, 0.0))
    check("payback not reported when never recovered", np.nan, discounted_payback(10, 100, 0.10))
    check("payback not reported for negative saving", np.nan, discounted_payback(-5, 0, 0.05))
    check("payback zero when K = 0 and saving positive", 0.0, discounted_payback(5, 0, 0.05))
    # zero-NPV boundary: NPV evaluated on the closed-form boundary must vanish
    m = np.linspace(1, 4, 13)
    for L0, M, D, K, r in ((6, 25, 0, 50, 0.05), (3, 50, 100, 100, 0.10), (12, 0, 50, 25, 0.0)):
        pb = breakeven_price_multiplier(m, L0, M, D, K, r)
        check(f"NPV = 0 on closed-form boundary (L0={L0}, M={M}, D={D}, K={K}, r={r})",
              np.zeros_like(m), npv(annual_saving(pb, m, L0, M, D), K, r), 1e-8)
    # discrete model equals annualised model when r = 0, K = 0 and the horizon is a whole
    # number of both replacement intervals (60 months: L0 = 6, L1 = 12)
    check("discrete = annualised when r = 0 and lives divide the horizon",
          npv(annual_saving(1.5, 2.0, 6.0, 25, 50), 0, 0.0), discrete_event_npv(1.5, 2.0, 6.0, 25, 50, 0, 0.0))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Sweeps
# --------------------------------------------------------------------------------------
def full_factorial() -> pd.DataFrame:
    """Every combination of L0, M, D, K, r, price multiplier and life multiplier (coarse export grid)."""
    step = A.v(A.STUDY1, "grid_step_export")
    plo, phi = A.v(A.STUDY1, "price_multiplier_range")
    llo, lhi = A.v(A.STUDY1, "life_multiplier_range")
    pm = np.round(np.arange(plo, phi + step / 2, step), 4)
    lm = np.round(np.arange(llo, lhi + step / 2, step), 4)
    grid = pd.DataFrame(list(itertools.product(L0_LIST, M_LIST, D_LIST, K_LIST, R_LIST, pm, lm)),
                        columns=["baseline_life_months", "maintenance_cost", "production_loss", "investment",
                                 "discount_rate", "price_multiplier", "life_multiplier"])
    return add_results(grid)


def add_results(df: pd.DataFrame) -> pd.DataFrame:
    """Add the model outputs (annual costs, saving, NPV, payback, break-even price) to a table of scenarios."""
    c0 = annual_cost(df.baseline_life_months, P0, df.maintenance_cost, df.production_loss)
    a = annual_saving(df.price_multiplier, df.life_multiplier, df.baseline_life_months, df.maintenance_cost, df.production_loss)
    df["annual_cost_incumbent"] = c0
    df["annual_cost_alternative"] = c0 - a
    df["annual_saving"] = a
    df["annual_saving_pct_of_incumbent"] = 100 * a / c0
    df["npv_5y"] = npv(a, df.investment, df.discount_rate)
    df["discounted_payback_years"] = discounted_payback(a.values, df.investment.values, df.discount_rate.values)
    df["recovered_within_horizon"] = ~np.isnan(df["discounted_payback_years"])
    df["breakeven_price_multiplier"] = breakeven_price_multiplier(df.life_multiplier, df.baseline_life_months,
                                                                  df.maintenance_cost, df.production_loss,
                                                                  df.investment, df.discount_rate)
    return df


def case_table() -> pd.DataFrame:
    """The two Table 6 cases evaluated in every combination of L0, M, D, K and r."""
    rows = []
    for key, (label, p, m) in CASES.items():
        for L0, M, D, K, r in itertools.product(L0_LIST, M_LIST, D_LIST, K_LIST, R_LIST):
            rows.append({"case": key, "label": label, "price_multiplier": p, "life_multiplier": m,
                         "baseline_life_months": L0, "maintenance_cost": M, "production_loss": D,
                         "investment": K, "discount_rate": r})
    return add_results(pd.DataFrame(rows))


def cumulative_table() -> pd.DataFrame:
    """Year-by-year cumulative discounted saving for the two cases at reference M, K and r."""
    rows = []
    for key, (label, p, m) in CASES.items():
        for L0, D in itertools.product(L0_LIST, D_LIST):
            cum = cumulative_discounted(annual_saving(p, m, L0, M_REF, D), K_REF, R_REF)
            for year, val in enumerate(cum):
                rows.append({"case": key, "baseline_life_months": L0, "maintenance_cost": M_REF, "production_loss": D,
                             "investment": K_REF, "discount_rate": R_REF, "year": year,
                             "cumulative_discounted_saving": val})
    return pd.DataFrame(rows)


def discrete_comparison() -> pd.DataFrame:
    """Annualised NPV against the discrete replacement-event cross-check, with and without residual credit."""
    rows = []
    for key, (label, p, m) in CASES.items():
        for L0, D, r in itertools.product(L0_LIST, D_LIST, R_LIST):
            ann = float(npv(annual_saving(p, m, L0, M_REF, D), K_REF, r))
            rows.append({"case": key, "baseline_life_months": L0, "alternative_life_months": L0 * m,
                         "maintenance_cost": M_REF, "production_loss": D, "investment": K_REF, "discount_rate": r,
                         "npv_annualised": ann,
                         "npv_discrete_events": discrete_event_npv(p, m, L0, M_REF, D, K_REF, r),
                         "npv_discrete_events_residual_credit": discrete_event_npv(p, m, L0, M_REF, D, K_REF, r, residual_credit=True)})
    df = pd.DataFrame(rows)
    df["discrete_minus_annualised"] = df.npv_discrete_events - df.npv_annualised
    df["discrete_residual_minus_annualised"] = df.npv_discrete_events_residual_credit - df.npv_annualised
    df["same_sign"] = np.sign(df.npv_discrete_events) == np.sign(df.npv_annualised)
    df["same_sign_residual"] = np.sign(df.npv_discrete_events_residual_credit) == np.sign(df.npv_annualised)
    return df


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _fine_grid():
    """Fine (life multiplier, price multiplier) axes used only for the heatmaps."""
    step = A.v(A.STUDY1, "grid_step_fine")
    plo, phi = A.v(A.STUDY1, "price_multiplier_range")
    llo, lhi = A.v(A.STUDY1, "life_multiplier_range")
    return np.arange(llo, lhi + step / 2, step), np.arange(plo, phi + step / 2, step)


def _heat_panel(ax, L0, M, D, K, r, vlim, annotate=True):
    """One NPV heatmap: colour = five-year NPV, black line = NPV 0, markers = the two Table 6 cases."""
    lm, pm = _fine_grid()
    LM, PM = np.meshgrid(lm, pm)
    z = npv(annual_saving(PM, LM, L0, M, D), K, r)
    im = ax.pcolormesh(lm, pm, z, cmap=S.DIV, vmin=-vlim, vmax=vlim, shading="auto", rasterized=True)
    ax.contour(lm, pm, z, levels=[0], colors=S.INK, linewidths=1.3)
    ax.set_xlim(lm[0], lm[-1])
    ax.set_ylim(pm[0], pm[-1])
    for key, (label, p, m) in CASES.items():
        ax.plot(m, p, CASE_MARKER[key], ms=6.5, mfc="white", mec=S.INK, mew=1.3, zorder=5)
        if annotate:
            ax.annotate(label, (m, p), xytext=(7, -3 if key == "pump" else 6), textcoords="offset points", fontsize=8.5,
                        va="top" if key == "pump" else "bottom",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    return im


def fig_npv_heatmaps_main():
    """Fig 1.1: NPV at reference L0, M, K, r; replacement in a planned shutdown (D = 0) against D = 100."""
    vlim = 1500
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True, constrained_layout=True)
    for ax, D, title in zip(axes, (0.0, 100.0), ("(a) Replacement in planned shutdown ($D$ = 0)",
                                                 "(b) Incremental production loss ($D$ = 100)")):
        im = _heat_panel(ax, L0_REF, M_REF, D, K_REF, R_REF, vlim)
        ax.set_xlabel("Service-life multiplier, $L_1/L_0$")
        S.panel_label(ax, title)
    axes[0].set_ylabel("Price multiplier, $P_1/P_0$")
    fig.legend(handles=[plt.Line2D([], [], color=S.INK, lw=1.3, label="NPV = 0 (NPV is negative above the line)")],
               loc="outside lower center")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02, extend="both")
    cb.set_label("Five-year NPV per component position\n(normalised units, $P_0$ = 100)")
    cb.outline.set_visible(False)
    S.save(fig, FIG / "fig1_1_npv_heatmaps_planned_vs_incremental")


def fig_npv_heatmaps_grid():
    """Fig 1.2: the same heatmap for every baseline life (rows) and production loss (columns)."""
    vlim = 3000
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 7.0), sharex=True, sharey=True, constrained_layout=True)
    for i, L0 in enumerate(L0_LIST):
        for j, D in enumerate(D_LIST):
            ax = axes[i, j]
            im = _heat_panel(ax, L0, M_REF, D, K_REF, R_REF, vlim, annotate=False)
            ax.set_title(f"$L_0$ = {L0:g} months, $D$ = {D:g}", fontsize=9.5)
            if i == 2:
                ax.set_xlabel("Service-life multiplier")
            if j == 0:
                ax.set_ylabel("Price multiplier")
    handles = [plt.Line2D([], [], marker=CASE_MARKER[k], ls="", mfc="white", mec=S.INK, mew=1.3, ms=6.5, label=CASES[k][0])
               for k in CASES] + [plt.Line2D([], [], color=S.INK, lw=1.3, label="NPV = 0")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02, extend="both")
    cb.set_label("Five-year NPV per component position (normalised units)")
    cb.outline.set_visible(False)
    S.save(fig, FIG / "fig1_2_npv_heatmaps_baseline_life_by_production_loss")


def fig_planned_vs_incremental(cases: pd.DataFrame):
    """Fig 1.3: five-year NPV of the two cases by baseline life and production loss (bars)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True, constrained_layout=True)
    sel = cases[(cases.maintenance_cost == M_REF) & (cases.investment == K_REF) & (cases.discount_rate == R_REF)]
    shades = ["#9ec5f4", "#3987e5", "#104281"]
    width = 0.26
    for ax, key in zip(axes, CASES):
        label, p, m = CASES[key]
        for j, D in enumerate(D_LIST):
            vals = [float(sel[(sel.case == key) & (sel.baseline_life_months == L0) & (sel.production_loss == D)].npv_5y.iloc[0])
                    for L0 in L0_LIST]
            x = np.arange(len(L0_LIST)) + (j - 1) * width
            name = "Planned shutdown, $D$ = 0" if D == 0 else f"Incremental loss, $D$ = {D:g}"
            ax.bar(x, vals, width * 0.92, color=shades[j], label=name)
            for xi, val in zip(x, vals):
                ax.text(xi, val + (25 if val >= 0 else -25), f"{val:.0f}", ha="center",
                        va="bottom" if val >= 0 else "top", fontsize=8, color=S.INK2)
        ax.axhline(0, color=S.INK2, lw=0.8)
        ax.set_xticks(range(len(L0_LIST)), [f"{L0:g}" for L0 in L0_LIST])
        ax.set_xlabel("Incumbent replacement interval, $L_0$ (months)")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        S.panel_label(ax, f"({'ab'[list(CASES).index(key)]}) {'Pump' if key == 'pump' else 'Valve trim'}: "
                          f"price {p:.2f}×, life {m:.2f}×")
    axes[0].set_ylabel("Five-year NPV per component position\n(normalised units)")
    axes[0].legend(loc="upper right")
    S.save(fig, FIG / "fig1_3_npv_planned_shutdown_vs_incremental_loss")


def fig_cumulative(cum: pd.DataFrame):
    """Fig 1.4: cumulative discounted saving over the horizon for the two cases, D = 0 and D = 100."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True, constrained_layout=True)
    styles = {0.0: "-", 100.0: "--"}
    for ax, key in zip(axes, CASES):
        label, p, m = CASES[key]
        for D, ls in styles.items():
            s = cum[(cum.case == key) & (cum.baseline_life_months == L0_REF) & (cum.production_loss == D)]
            ax.plot(s.year, s.cumulative_discounted_saving, ls, color=CASE_COLOR[key], marker=CASE_MARKER[key], ms=4,
                    label="Planned shutdown, $D$ = 0" if D == 0 else "Incremental loss, $D$ = 100")
            ax.annotate(f"{s.cumulative_discounted_saving.iloc[-1]:.0f}", (T, s.cumulative_discounted_saving.iloc[-1]),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=S.INK2)
        ax.axhline(0, color=S.INK2, lw=0.8)
        ax.set_xlabel("Year")
        ax.set_xlim(0, T + 0.45)
        ax.set_xticks(range(T + 1))
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left")
        S.panel_label(ax, f"({'ab'[list(CASES).index(key)]}) {label}")
    axes[0].set_ylabel("Cumulative discounted saving\nper component position (normalised units)")
    S.save(fig, FIG / "fig1_4_cumulative_discounted_savings")


# --------------------------------------------------------------------------------------
def main():
    family = S.apply_style()
    DATA.mkdir(parents=True, exist_ok=True)
    # record the exact inputs used next to the results
    A.export_assumptions(OUT, "study1")

    # 1. analytical tests first; the script stops here if the model is wrong
    val = validate()
    val.to_csv(DATA / "validation_tests.csv", index=False)

    # 2. sweeps, saved as CSV
    grid = full_factorial()
    grid.to_csv(DATA / "full_factorial_sweep.csv", index=False, float_format="%.4f")
    cases = case_table()
    cases.to_csv(DATA / "report_cases_all_scenarios.csv", index=False, float_format="%.4f")
    cum = cumulative_table()
    cum.to_csv(DATA / "cumulative_discounted_savings.csv", index=False, float_format="%.4f")
    disc = discrete_comparison()
    disc.to_csv(DATA / "annualised_vs_discrete_event.csv", index=False, float_format="%.4f")

    # 3. figures
    fig_npv_heatmaps_main()
    fig_npv_heatmaps_grid()
    fig_planned_vs_incremental(cases)
    fig_cumulative(cum)

    # 4. headline numbers quoted in the report text, saved as key_results.json
    ref = cases[(cases.maintenance_cost == M_REF) & (cases.investment == K_REF) & (cases.discount_rate == R_REF)]
    key = {
        "font_family": family,
        "validation_tests_passed": int(val.passed.sum()), "validation_tests_total": int(len(val)),
        "full_factorial_rows": int(len(grid)),
        "share_of_grid_with_positive_npv": float((grid.npv_5y > 0).mean()),
        "case_scenarios_per_case": int(len(cases) / 2),
        "case_scenarios_positive_npv": {k: int((cases[cases.case == k].npv_5y > 0).sum()) for k in CASES},
        "case_scenarios_not_recovered": {k: int((~cases[cases.case == k].recovered_within_horizon).sum()) for k in CASES},
        "case_npv_range": {k: [float(cases[cases.case == k].npv_5y.min()), float(cases[cases.case == k].npv_5y.max())] for k in CASES},
        "discrete_vs_annualised": {
            "rows": int(len(disc)),
            "same_sign_no_residual": int(disc.same_sign.sum()),
            "same_sign_with_residual": int(disc.same_sign_residual.sum()),
            "difference_range_no_residual": [float(disc.discrete_minus_annualised.min()), float(disc.discrete_minus_annualised.max())],
            "difference_range_with_residual": [float(disc.discrete_residual_minus_annualised.min()),
                                               float(disc.discrete_residual_minus_annualised.max())],
        },
    }
    with open(DATA / "key_results.json", "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)

    # 5. console summary
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    print("== validation =="); print(val[["test", "passed"]].to_string(index=False))
    print("== reference scenario (M=%g, K=%g, r=%g) ==" % (M_REF, K_REF, R_REF))
    print(ref[["case", "baseline_life_months", "production_loss", "annual_saving", "annual_saving_pct_of_incumbent",
               "npv_5y", "discounted_payback_years", "breakeven_price_multiplier"]].round(3).to_string(index=False))
    print("== cases with non-positive NPV or no recovery ==")
    bad = cases[(cases.npv_5y <= 0)]
    print(bad[["case", "baseline_life_months", "maintenance_cost", "production_loss", "investment", "discount_rate",
               "annual_saving", "npv_5y"]].round(2).to_string(index=False))
    print("== annual saving by case, L0, M, D ==")
    print(cases[(cases.investment == 0) & (cases.discount_rate == 0)]
          .pivot_table(index=["case", "baseline_life_months"], columns=["maintenance_cost", "production_loss"],
                       values="annual_saving").round(1).to_string())
    print("== discrete vs annualised (L0 = 6) ==")
    print(disc[disc.baseline_life_months == 6].round(1).to_string(index=False))
    print("== key =="); print(json.dumps(key, indent=2))


if __name__ == "__main__":
    main()
