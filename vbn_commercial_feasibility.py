"""Study 2 - Commercial feasibility for VBN: the mutually viable price range.

Question: under which prices, production costs and sales volumes can both the end
user and VBN benefit?

Model (normalised money, conventional component price P0 = 100):

    Pmax   = (L1/L0) (P0 + M0 + D0) - M1 - D1     end user's price ceiling (equal annual expenditure)
    Q      = 12 N a / L1                          steady-state annual demand (report eq. 3)
    pv_min = cv + (F/H + Av) / Q                  VBN's minimum selling price (undiscounted recovery)
    feasible  <=>  pv_min + B <= Pmax             B = downstream amount per unit

Application structure
    valve trim : VBN supplies the complete equivalent replacement part. B = B_channel.
    slurry pump: VBN supplies only the insert; the end user buys the COMPLETE reinforced
                 cast component. B = B_host + B_channel, where B_host is the amount the
                 OEM keeps for the host casting. Pmax is therefore always the ceiling for
                 the complete component, and (Pmax - B) is the ceiling for VBN's insert revenue.

Every input is an illustrative scenario assumption (see assumptions.py). The outputs are
acceptance conditions, NOT actual VBN prices, margins, demand or profitability.

Run:  python vbn_commercial_feasibility.py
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
OUT = BASE / "results" / "study2_commercial_feasibility"
DATA = OUT / "data"
FIG = OUT / "figures"

# Inputs. Every value is read from assumptions.py; nothing is set here.
# *_LIST are the swept scenario values, *_REF the reference assumptions used in the figures.
P0 = A.v(A.COMMON, "P0")
L0_LIST = A.v(A.COMMON, "baseline_life_months")
L0_REF = A.v(A.COMMON, "baseline_life_reference")
N_REF = A.v(A.STUDY2, "installed_positions_reference")
A_LIST = A.v(A.STUDY2, "adoption_share")
A_REF = A.v(A.STUDY2, "adoption_share_reference")
F_REF = A.v(A.STUDY2, "development_expenditure_reference")
H_LIST = A.v(A.STUDY2, "recovery_period_years")
H_REF = A.v(A.STUDY2, "recovery_period_reference")
B_LIST = A.v(A.STUDY2, "channel_cost_per_unit")
B_REF = A.v(A.STUDY2, "channel_cost_reference")
AV = A.v(A.STUDY2, "annual_fixed_cost")
# Base case is a parts-only comparison (M = D = 0 for both options), as in report Table 6.
M0 = A.v(A.STUDY2, "maintenance_cost_incumbent")
M1 = A.v(A.STUDY2, "maintenance_cost_alternative")
D0 = A.v(A.STUDY2, "production_loss_incumbent")
D1 = A.v(A.STUDY2, "production_loss_alternative")
# Per application: B_host is the amount the OEM keeps for the host casting (zero for the valve trim),
# cv the reference VBN variable cost per unit.
APPS = {k: {"label": d["label"], "short": d["short"], "B_host": d["host_component_amount"]["value"],
            "cv": d["variable_cost_reference"]["value"]} for k, d in A.APPLICATIONS.items()}
APP_ORDER = ["valve", "pump"]


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def price_ceiling(m, M0=M0, D0=D0, M1=M1, D1=D1):
    """End user's maximum acceptable price for the complete component."""
    return np.asarray(m, float) * (P0 + M0 + D0) - M1 - D1


def annual_demand(N, a, L0, m):
    """Q = 12 N a / L1, units per year at steady state, one VBN unit per replacement."""
    return 12.0 * np.asarray(N, float) * a / (L0 * np.asarray(m, float))


def supplier_floor(cv, F, H, Q, Av=AV):
    """VBN's minimum selling price, pv_min = cv + (F/H + Av)/Q."""
    with np.errstate(divide="ignore"):
        return cv + (F / H + Av) / np.asarray(Q, float)


def price_margin(m, N, a, L0, cv, F, H, B, Av=AV, M0=M0, D0=D0, M1=M1, D1=D1):
    """Width of the mutually viable price range: Pmax - (pv_min + B). Feasible if >= 0."""
    return price_ceiling(m, M0, D0, M1, D1) - supplier_floor(cv, F, H, annual_demand(N, a, L0, m), Av) - B


def min_life_multiplier(N, a, L0, cv, F, H, B, Av=AV, M0=M0, D0=D0, M1=M1, D1=D1):
    """Smallest L1/L0 satisfying the feasibility condition (closed form), inf if none exists.

    Pmax - pv_min - B = m (S0 - k) - (cv + B + M1 + D1),  k = (F/H + Av) L0 / (12 N a),
    so a solution exists only if S0 > k, i.e. if the incumbent's annual expenditure on the
    adopted positions exceeds VBN's annual fixed-cost recovery.
    """
    S0 = P0 + M0 + D0
    k = (F / H + Av) * L0 / (12.0 * np.asarray(N, float) * a)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (np.asarray(cv, float) + B + M1 + D1) / (S0 - k)
    return np.where(S0 - k > 0, m, np.inf)


def min_population(m, a, L0, cv, F, H, B, Av=AV, M0=M0, D0=D0, M1=M1, D1=D1):
    """Smallest eligible installed population satisfying feasibility at the ceiling price, inf if none."""
    unit = price_ceiling(m, M0, D0, M1, D1) - B - np.asarray(cv, float)  # contribution per unit at the ceiling
    with np.errstate(divide="ignore", invalid="ignore"):
        n = (F / H + Av) * L0 * np.asarray(m, float) / (12.0 * a * unit)
    return np.where(unit > 0, n, np.inf)


def annual_contribution(m, N, a, L0, cv, pv):
    """G = Q (pv - cv), contribution before fixed overhead and development expenditure (report eq. 4)."""
    return annual_demand(N, a, L0, m) * (pv - cv)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validate() -> pd.DataFrame:
    """Analytical test cases with known answers. The script stops if one fails; results go to validation_tests.csv."""
    rows = []

    def check(name, expected, obtained, tol=1e-9):
        ok = bool(np.allclose(obtained, expected, atol=tol, rtol=0))
        rows.append({"test": name, "expected": np.round(np.atleast_1d(np.asarray(expected, float)), 6).tolist(),
                     "obtained": np.round(np.atleast_1d(np.asarray(obtained, float)), 6).tolist(), "passed": ok})
        assert ok, f"validation failed: {name}: expected {expected}, obtained {obtained}"

    # worked example: P0 100, L0 6, life 2x, N 100, a 25 %, cv 100, F 10 000, H 3, B 20, Av 0, M = D = 0
    q = annual_demand(100, 0.25, 6, 2.0)
    check("worked example: customer price ceiling", 200.0, price_ceiling(2.0, 0, 0, 0, 0))
    check("worked example: annual recurring demand", 25.0, q)
    check("worked example: minimum end-user price", 253.333333, supplier_floor(100, 10000, 3, q, 0) + 20, 1e-6)
    check("worked example: available price range", -53.333333, price_margin(2.0, 100, 0.25, 6, 100, 10000, 3, 20, 0, 0, 0, 0, 0), 1e-6)
    check("ceiling with maintenance and loss: 2 x (100+25+50) - 25 - 50", 275.0, price_ceiling(2.0, 25, 50, 25, 50))
    check("no life improvement, no other costs: ceiling equals P0", 100.0, price_ceiling(1.0, 0, 0, 0, 0))
    check("F = 0 and Av = 0: supplier floor equals cv", 80.0, supplier_floor(80, 0, 3, 10, 0))
    check("demand halves when life doubles", 0.5, annual_demand(100, 0.25, 6, 2.0) / annual_demand(100, 0.25, 6, 1.0))
    # closed forms must sit exactly on the feasibility boundary
    for N, a, L0, cv, F, H, B in ((250, 0.25, 6, 100, 10000, 3, 20), (1000, 0.5, 3, 30, 30000, 5, 150), (50, 0.1, 12, 60, 5000, 1, 0)):
        mm = min_life_multiplier(N, a, L0, cv, F, H, B)
        if np.isfinite(mm):
            check(f"margin = 0 at closed-form minimum life multiplier (N={N}, a={a}, L0={L0}, cv={cv}, F={F}, H={H}, B={B})",
                  0.0, price_margin(mm, N, a, L0, cv, F, H, B), 1e-8)
        nn = min_population(2.5, a, L0, cv, F, H, B)
        if np.isfinite(nn):
            check(f"margin = 0 at closed-form minimum population (a={a}, L0={L0}, cv={cv}, F={F}, H={H}, B={B})",
                  0.0, price_margin(2.5, nn, a, L0, cv, F, H, B), 1e-8)
    check("no feasible lifetime when annual incumbent spend <= annual fixed recovery", np.inf,
          min_life_multiplier(10, 0.25, 6, 100, 10000, 3, 20))
    # pump structure: insert revenue ceiling = complete-component ceiling - host amount - channel
    check("pump: insert revenue ceiling at life 1.5x, B_host 100, B_channel 20", 30.0, price_ceiling(1.5, 0, 0, 0, 0) - 100 - 20)
    check("contribution: Q (pv - cv)", 25 * (150 - 100), annual_contribution(2.0, 100, 0.25, 6, 100, 150))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Sweeps
# --------------------------------------------------------------------------------------
def full_grid() -> pd.DataFrame:
    """Every combination of application, N, a, L0, life multiplier, cv, F, H and channel amount."""
    rows = list(itertools.product(APP_ORDER, A.v(A.STUDY2, "installed_positions_grid"), A_LIST, L0_LIST,
                                  A.v(A.STUDY2, "life_multiplier_grid"), A.v(A.STUDY2, "variable_cost_grid"),
                                  A.v(A.STUDY2, "development_expenditure_grid"), H_LIST, B_LIST))
    df = pd.DataFrame(rows, columns=["application", "installed_positions", "adoption_share", "baseline_life_months",
                                     "life_multiplier", "variable_cost", "development_expenditure", "recovery_years",
                                     "channel_amount"])
    return add_results(df)


def add_results(df: pd.DataFrame, M=0.0, D=0.0) -> pd.DataFrame:
    """Add ceiling, demand, VBN floor, price-range width and the closed-form thresholds to a table of scenarios.

    M and D are the per-replacement maintenance cost and incremental production loss, assumed identical
    for the incumbent and the alternative.
    """
    df["host_component_amount"] = df.application.map(lambda k: APPS[k]["B_host"])
    df["downstream_amount_total"] = df.host_component_amount + df.channel_amount
    df["maintenance_cost"] = M
    df["production_loss"] = D
    q = annual_demand(df.installed_positions, df.adoption_share, df.baseline_life_months, df.life_multiplier)
    df["annual_demand_units"] = q
    df["customer_price_ceiling"] = price_ceiling(df.life_multiplier, M, D, M, D)
    df["vbn_revenue_ceiling"] = df.customer_price_ceiling - df.downstream_amount_total
    df["vbn_min_selling_price"] = supplier_floor(df.variable_cost, df.development_expenditure, df.recovery_years, q)
    df["min_end_user_price"] = df.vbn_min_selling_price + df.downstream_amount_total
    df["price_range_width"] = df.customer_price_ceiling - df.min_end_user_price
    df["feasible"] = df.price_range_width >= 0
    df["max_allowable_variable_cost"] = df.vbn_revenue_ceiling - (df.development_expenditure / df.recovery_years + AV) / q
    df["min_life_multiplier"] = min_life_multiplier(df.installed_positions, df.adoption_share, df.baseline_life_months,
                                                    df.variable_cost, df.development_expenditure, df.recovery_years,
                                                    df.downstream_amount_total, AV, M, D, M, D)
    df["min_installed_positions"] = min_population(df.life_multiplier, df.adoption_share, df.baseline_life_months,
                                                   df.variable_cost, df.development_expenditure, df.recovery_years,
                                                   df.downstream_amount_total, AV, M, D, M, D)
    return df


def case_table() -> pd.DataFrame:
    """The two illustrative report cases (Table 6) at reference assumptions, for three cost scenarios."""
    frames = []
    for name, (M, D) in A.v(A.STUDY2, "cost_scenarios").items():
        rows = []
        for app in APP_ORDER:
            for N in A.v(A.STUDY2, "installed_positions_grid"):
                rows.append({"application": app, "installed_positions": N, "adoption_share": A_REF,
                             "baseline_life_months": L0_REF,
                             "life_multiplier": A.CASES[app]["life_multiplier"]["value"],
                             "variable_cost": APPS[app]["cv"], "development_expenditure": F_REF,
                             "recovery_years": H_REF, "channel_amount": B_REF})
        df = add_results(pd.DataFrame(rows), M, D)
        df.insert(0, "cost_scenario", name)
        # the end-user price used as an illustration in report Table 6, and what it leaves for VBN
        df["report_case_end_user_price"] = df.application.map(lambda k: P0 * A.CASES[k]["price_multiplier"]["value"])
        df["vbn_revenue_at_report_case_price"] = df.report_case_end_user_price - df.downstream_amount_total
        df["report_case_price_covers_vbn_floor"] = df.vbn_revenue_at_report_case_price >= df.vbn_min_selling_price
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def tradeoff_table() -> pd.DataFrame:
    """Demand and contribution against life multiplier (valve-trim structure, reference assumptions)."""
    m = np.round(np.arange(1.0, 4.0001, 0.05), 4)
    app = APPS["valve"]
    B = app["B_host"] + B_REF
    rows = []
    fixed_pv = P0 * A.CASES["valve"]["price_multiplier"]["value"] - B  # end-user price held at 1.5 x P0
    for L0 in L0_LIST:
        q = annual_demand(N_REF, A_REF, L0, m)
        pv_ceiling = price_ceiling(m) - B
        for mi, qi, pvi in zip(m, q, pv_ceiling):
            rows.append({"baseline_life_months": L0, "life_multiplier": mi, "annual_demand_units": qi,
                         "contribution_price_at_ceiling": qi * (pvi - app["cv"]),
                         "contribution_fixed_end_user_price_1.5x": qi * (fixed_pv - app["cv"]),
                         "annual_fixed_recovery_F_over_H": F_REF / H_REF})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def fig_feasibility_heatmaps():
    """Fig 2.1: width of the viable price range over life multiplier and installed positions, per application and adoption share."""
    m = np.linspace(1.0, 4.0, 301)
    N = np.logspace(1, 3, 301)
    MM, NN = np.meshgrid(m, N)
    vlim = 200
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.2), sharex=True, sharey=True, constrained_layout=True)
    for i, app in enumerate(APP_ORDER):
        B = APPS[app]["B_host"] + B_REF
        for j, a in enumerate(A_LIST):
            ax = axes[i, j]
            z = price_margin(MM, NN, a, L0_REF, APPS[app]["cv"], F_REF, H_REF, B)
            im = ax.pcolormesh(m, N, z, cmap=S.DIV, vmin=-vlim, vmax=vlim, shading="auto", rasterized=True)
            ax.contour(m, N, z, levels=[0], colors=S.INK, linewidths=1.3)
            ax.set_yscale("log")
            ax.set_title(f"{APPS[app]['short']}, adoption {100 * a:.0f} %", fontsize=9.5)
            case_m = A.CASES[app]["life_multiplier"]["value"]
            ax.axvline(case_m, color=S.INK2, lw=0.8, ls=":")
            if i == 1:
                ax.set_xlabel("Service-life multiplier, $L_1/L_0$")
            if j == 0:
                ax.set_ylabel("Eligible installed positions, $N$")
    handles = [plt.Line2D([], [], color=S.INK, lw=1.3, label="Feasibility boundary (price range width = 0)"),
               plt.Line2D([], [], color=S.INK2, lw=0.8, ls=":", label="Illustrative life multiplier of report Table 6")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02, extend="both")
    cb.set_label("Width of mutually viable price range, $P_{max} - (p_{v,min} + B)$\n(normalised units; negative = not feasible)")
    cb.outline.set_visible(False)
    S.save(fig, FIG / "fig2_1_feasibility_heatmaps")


def fig_price_corridor():
    """Fig 2.2: end-user price ceiling against the supplier-and-channel floor for three installed populations."""
    m = np.linspace(1.0, 4.0, 601)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True, constrained_layout=True)
    n_lines = [(100, ":"), (N_REF, "-"), (1000, "--")]
    for ax, app in zip(axes, APP_ORDER):
        B = APPS[app]["B_host"] + B_REF
        ceiling = price_ceiling(m)
        ax.plot(m, ceiling, color=S.BLUE, lw=2, label="End-user price ceiling, $P_{max}$")
        for N, ls in n_lines:
            floor = supplier_floor(APPS[app]["cv"], F_REF, H_REF, annual_demand(N, A_REF, L0_REF, m)) + B
            ax.plot(m, floor, color=S.ORANGE, ls=ls, lw=1.8 if N == N_REF else 1.3,
                    label=f"Supplier and channel price floor, $N$ = {N:g}")
            if N == N_REF:
                ax.fill_between(m, floor, ceiling, where=ceiling >= floor, color=S.BLUE, alpha=0.14, lw=0,
                                label=f"Mutually viable price range, $N$ = {N:g}")
                mm = float(min_life_multiplier(N, A_REF, L0_REF, APPS[app]["cv"], F_REF, H_REF, B))
                if 1.0 <= mm <= 4.0:
                    ax.plot(mm, price_ceiling(mm), "o", ms=5.5, mfc="white", mec=S.INK, mew=1.2, zorder=5)
                    ax.annotate(f"minimum life\nmultiplier {mm:.2f}×", (mm, price_ceiling(mm)), xytext=(12, -16),
                                textcoords="offset points", fontsize=8.5, color=S.INK2, ha="left", va="top", zorder=6,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
        ax.set_xlim(1, 4)
        ax.set_ylim(0, 460)
        ax.set_xlabel("Service-life multiplier, $L_1/L_0$")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        S.panel_label(ax, f"({'ab'[APP_ORDER.index(app)]}) {APPS[app]['short']}: "
                          + ("complete trim part" if app == "valve" else "complete reinforced component"))
    axes[0].set_ylabel("End-user price per component\n(normalised units, $P_0$ = 100)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2)
    S.save(fig, FIG / "fig2_2_price_corridor")


def fig_min_population():
    """Fig 2.3: smallest installed population that makes the case feasible, for three development expenditures."""
    m = np.linspace(1.0, 4.0, 601)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True, constrained_layout=True)
    f_values = [5000.0, 10000.0, 30000.0]
    for ax, app in zip(axes, APP_ORDER):
        B = APPS[app]["B_host"] + B_REF
        for F, color in zip(f_values, S.SERIES):
            n = min_population(m, A_REF, L0_REF, APPS[app]["cv"], F, H_REF, B)
            n = np.where(np.isfinite(n), n, np.nan)
            ax.plot(m, n, color=color, label=f"$F$ = {F:,.0f}")
            limit = F / H_REF * L0_REF / (12 * A_REF * P0)  # asymptote for large life multipliers (M = D = 0)
            ax.annotate(f"{n[-1]:.0f}", (4.0, n[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=S.INK2)
        m_zero = (APPS[app]["cv"] + B) / P0
        ax.axvline(m_zero, color=S.MUTED, lw=0.8, ls="--")
        ax.text(m_zero + 0.38, 7500, f"no unit contribution at or below {m_zero:.2f}×", fontsize=8.5, color=S.INK2, va="top")
        ax.axhspan(10, 1000, color=S.GRID, alpha=0.45, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(5, 10000)
        ax.set_xlim(1, 4.25)
        ax.set_xlabel("Service-life multiplier, $L_1/L_0$")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        S.panel_label(ax, f"({'ab'[APP_ORDER.index(app)]}) {APPS[app]['short']}")
    axes[0].set_ylabel("Minimum eligible installed positions, $N_{min}$")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color=S.GRID, alpha=0.8))
    l.append("Swept population range (10–1,000)")
    fig.legend(h, l, loc="outside lower center", ncol=4)
    S.save(fig, FIG / "fig2_3_minimum_installed_population")


def fig_cost_sensitivity():
    """Fig 2.4: minimum life multiplier as VBN variable cost and channel amount change."""
    cv = np.linspace(30, 250, 221)
    bch = np.linspace(0, 50, 201)
    CV, BCH = np.meshgrid(cv, bch)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True, constrained_layout=True)
    cmap = S.SEQ.copy()
    cmap.set_over(S.NOT_FEASIBLE)
    for ax, app in zip(axes, APP_ORDER):
        z = min_life_multiplier(N_REF, A_REF, L0_REF, CV, F_REF, H_REF, APPS[app]["B_host"] + BCH)
        im = ax.pcolormesh(cv, bch, z, cmap=cmap, vmin=1.0, vmax=4.0, shading="auto", rasterized=True)
        cs = ax.contour(cv, bch, z, levels=[1.5, 2.0, 3.0], colors=S.INK, linewidths=0.9)
        ax.clabel(cs, fmt=lambda x: f"{x:g}×", fontsize=8.5, inline_spacing=2)
        ax.contour(cv, bch, z, levels=[4.0], colors=S.INK, linewidths=0.9)
        ax.plot(APPS[app]["cv"], B_REF, "o", ms=6, mfc="white", mec=S.INK, mew=1.2, clip_on=False, zorder=5)
        ax.annotate("reference", (APPS[app]["cv"], B_REF), xytext=(7, 5), textcoords="offset points", fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        ax.set_xlabel("VBN variable cost per unit, $c_v$" + (" (insert)" if app == "pump" else " (trim part)"))
        S.panel_label(ax, f"({'ab'[APP_ORDER.index(app)]}) {APPS[app]['short']}")
    axes[0].set_ylabel("Channel amount per unit, $B_{channel}$")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02, extend="max")
    cb.set_label("Minimum service-life multiplier for feasibility\n(grey: above 4×, outside the swept range)")
    cb.outline.set_visible(False)
    S.save(fig, FIG / "fig2_4_sensitivity_variable_cost_and_channel")


def fig_tradeoff(trade: pd.DataFrame):
    """Fig 2.5: longer life lowers recurring demand; contribution with the price at the ceiling and at a fixed price."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)
    ax = axes[0]
    for L0, color in zip(L0_LIST, S.SERIES):
        s = trade[trade.baseline_life_months == L0]
        ax.plot(s.life_multiplier, s.annual_demand_units, color=color)
        ax.annotate(f"$L_0$ = {L0:g} months", (s.life_multiplier.iloc[0], s.annual_demand_units.iloc[0]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5)
    ax.set_xlabel("Service-life multiplier, $L_1/L_0$")
    ax.set_ylabel("Annual recurring demand, $Q$ (units)")
    ax.set_xlim(1, 4)
    ax.set_ylim(0, None)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    S.panel_label(ax, "(a) Demand falls as life increases")

    ax = axes[1]
    s = trade[trade.baseline_life_months == L0_REF]
    ax.plot(s.life_multiplier, s.contribution_price_at_ceiling, color=S.BLUE, label="Price follows the end-user ceiling")
    ax.plot(s.life_multiplier, s["contribution_fixed_end_user_price_1.5x"], color=S.ORANGE,
            label="End-user price fixed at 1.5 × $P_0$")
    ax.axhline(F_REF / H_REF, color=S.MUTED, lw=0.9, ls="--")
    ax.text(3.97, F_REF / H_REF + 250, "annual development recovery, $F/H$", fontsize=8.5, color=S.INK2, ha="right")
    ax.axhline(0, color=S.INK2, lw=0.8)
    ax.set_xlabel("Service-life multiplier, $L_1/L_0$")
    ax.set_ylabel("Annual contribution, $G = Q(p_v - c_v)$\n(normalised units)")
    ax.set_xlim(1, 4)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    S.panel_label(ax, f"(b) Contribution, valve trim, $L_0$ = {L0_REF:g} months")
    S.save(fig, FIG / "fig2_5_life_versus_demand_tradeoff")


# --------------------------------------------------------------------------------------
def main():
    family = S.apply_style()
    DATA.mkdir(parents=True, exist_ok=True)
    # record the exact inputs used next to the results
    A.export_assumptions(OUT, "study2")

    # 1. analytical tests first; the script stops here if the model is wrong
    val = validate()
    val.to_csv(DATA / "validation_tests.csv", index=False)

    # 2. sweeps, saved as CSV
    grid = full_grid()
    grid.to_csv(DATA / "full_grid_sweep.csv", index=False, float_format="%.4f")
    cases = case_table()
    cases.to_csv(DATA / "report_cases_reference_assumptions.csv", index=False, float_format="%.4f")
    trade = tradeoff_table()
    trade.to_csv(DATA / "life_versus_demand_tradeoff.csv", index=False, float_format="%.4f")

    # reference-assumption thresholds per application
    ref_rows = []
    for app in APP_ORDER:
        for bch in B_LIST:
            B = APPS[app]["B_host"] + bch
            for N in (100, N_REF, 1000):
                ref_rows.append({"application": app, "channel_amount": bch, "downstream_amount_total": B,
                                 "installed_positions": N, "variable_cost": APPS[app]["cv"],
                                 "min_life_multiplier": float(min_life_multiplier(N, A_REF, L0_REF, APPS[app]["cv"], F_REF, H_REF, B)),
                                 "min_life_multiplier_no_development_cost": (APPS[app]["cv"] + B) / P0})
    ref = pd.DataFrame(ref_rows)
    ref.to_csv(DATA / "minimum_life_multiplier_reference.csv", index=False, float_format="%.4f")

    # smallest installed population for each F, H and life multiplier at reference assumptions
    npop_rows = []
    for app in APP_ORDER:
        B = APPS[app]["B_host"] + B_REF
        for F in A.v(A.STUDY2, "development_expenditure_grid"):
            for H in H_LIST:
                for m in A.v(A.STUDY2, "life_multiplier_grid"):
                    npop_rows.append({"application": app, "development_expenditure": F, "recovery_years": H,
                                      "life_multiplier": m, "adoption_share": A_REF, "baseline_life_months": L0_REF,
                                      "variable_cost": APPS[app]["cv"], "downstream_amount_total": B,
                                      "min_installed_positions": float(min_population(m, A_REF, L0_REF, APPS[app]["cv"], F, H, B))})
    npop = pd.DataFrame(npop_rows)
    npop.to_csv(DATA / "minimum_installed_population.csv", index=False, float_format="%.4f")

    # 3. figures
    fig_feasibility_heatmaps()
    fig_price_corridor()
    fig_min_population()
    fig_cost_sensitivity()
    fig_tradeoff(trade)

    # 4. headline numbers quoted in the report text, saved as key_results.json
    t6 = trade[trade.baseline_life_months == L0_REF].set_index("life_multiplier")
    key = {
        "font_family": family,
        "validation_tests_passed": int(val.passed.sum()), "validation_tests_total": int(len(val)),
        "grid_rows": int(len(grid)),
        "grid_feasible_share": {app: float(grid[grid.application == app].feasible.mean()) for app in APP_ORDER},
        "grid_feasible_share_by_life_multiplier": {
            app: {str(m): float(g.feasible.mean()) for m, g in grid[grid.application == app].groupby("life_multiplier")}
            for app in APP_ORDER},
        "tradeoff_L0_ref": {str(m): {"Q": float(t6.loc[m, "annual_demand_units"]),
                                     "G_ceiling": float(t6.loc[m, "contribution_price_at_ceiling"]),
                                     "G_fixed_price": float(t6.loc[m, "contribution_fixed_end_user_price_1.5x"])}
                            for m in (1.0, 1.5, 2.0, 3.0, 4.0)},
    }
    with open(DATA / "key_results.json", "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)

    # 5. console summary
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    print("== validation =="); print(val[["test", "passed"]].to_string(index=False))
    print("== report cases, reference assumptions ==")
    print(cases[["cost_scenario", "application", "installed_positions", "life_multiplier", "annual_demand_units",
                 "customer_price_ceiling", "vbn_revenue_ceiling", "vbn_min_selling_price", "price_range_width", "feasible",
                 "max_allowable_variable_cost", "min_installed_positions", "vbn_revenue_at_report_case_price",
                 "report_case_price_covers_vbn_floor"]].round(2).to_string(index=False))
    print("== min life multiplier, reference =="); print(ref.round(3).to_string(index=False))
    print("== min population (H = 3) =="); print(npop[npop.recovery_years == 3].round(1).to_string(index=False))
    print("== key =="); print(json.dumps(key, indent=2))


if __name__ == "__main__":
    main()
