"""Study 3 - Robustness of the weighted opportunity-screening matrix (report Table 2).

Exhaustive bounded sensitivity analysis: every one of the nine criterion weights is
multiplied by 0.75 or 1.25 (2^9 = 512 combinations), the weights are renormalised to
sum to one, and the five applications are re-scored and re-ranked. The analysis is run
for the original matrix and for the alternative scenario of report Table 4
(valve replacement-frequency score 3 -> 4), giving 1,024 evaluations.

The share of tested combinations in which an application holds a rank is a property
of this bounded test design. It is NOT a probability of commercial success.

Run:  python screening_robustness.py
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
OUT = BASE / "results" / "study3_screening_robustness"
DATA = OUT / "data"
FIG = OUT / "figures"

# Report Table 2: weights (9 criteria) and scores (criteria x applications), read from assumptions.py.
W0 = np.array(A.v(A.STUDY3, "weights"), dtype=float)
SCORES = np.array(A.v(A.STUDY3, "scores"), dtype=float)  # (criteria, applications)
APPS = A.APPLICATION_NAMES
CRIT = A.CRITERIA
TOL = A.v(A.STUDY3, "tie_tolerance")
# Column positions of the applications compared in detail, and the row of the criterion changed in Table 4.
I_VALVE, I_CHOKE, I_PUMP = 4, 3, 0
I_REPL = 1  # replacement-frequency criterion


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def scenario_scores(name: str) -> np.ndarray:
    """Score matrix: 'original' is Table 2; 'alternative' raises the valve replacement-frequency score to 4 (Table 4)."""
    s = SCORES.copy()
    if name == "alternative":
        s[I_REPL, I_VALVE] = A.v(A.STUDY3, "alternative_valve_replacement_frequency")
    return s


def weighted_totals(weights: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Equation (1) of the report: S_j = sum_i w_i s_ij. weights may be (n, 9)."""
    return np.atleast_2d(weights) @ scores


def competition_rank(totals: np.ndarray, tol: float = TOL) -> np.ndarray:
    """Rank 1 = highest. Scores within `tol` share the same (best) rank: 1, 2, 2, 4."""
    totals = np.atleast_2d(totals)
    better = (totals[:, None, :] - totals[:, :, None]) > tol  # [n, j, k]: k beats j
    return 1 + better.sum(axis=2)


def weight_combinations(low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """All 2^9 multiplier vectors and the corresponding normalised weight vectors."""
    mult = np.array(list(itertools.product([low, high], repeat=len(W0))))
    w = mult * W0
    w = w / w.sum(axis=1, keepdims=True)
    return mult, w


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def validate() -> pd.DataFrame:
    """Analytical test cases with known answers. The script stops if one fails; results go to validation_tests.csv."""
    rows = []

    def check(name, expected, obtained, tol=1e-12):
        ok = bool(np.allclose(obtained, expected, atol=tol, rtol=0))
        def show(x):
            x = np.round(np.atleast_1d(np.asarray(x, dtype=float)), 6)
            if x.size > 10:
                return f"{x.size} values, min {x.min():g}, max {x.max():g}"
            return json.dumps(x.tolist())

        rows.append({"test": name, "expected": show(expected), "obtained": show(obtained), "passed": ok})
        assert ok, f"validation failed: {name}: expected {expected}, obtained {obtained}"

    check("weights sum to one", 1.0, W0.sum())
    check("original unrounded totals (Table 2)", A.v(A.STUDY3, "expected_totals"),
          weighted_totals(W0, scenario_scores("original"))[0])
    check("alternative valve total (Table 4)", A.v(A.STUDY3, "expected_alternative_valve_total"),
          weighted_totals(W0, scenario_scores("alternative"))[0, I_VALVE])
    mult, w = weight_combinations(0.75, 1.25)
    check("number of weight combinations", 512, len(w))
    check("all combinations unique", 512, len(np.unique(mult, axis=0)))
    check("every normalised weight vector sums to one", np.ones(512), w.sum(axis=1))
    # multiplying every weight by the same factor must reproduce the original weights
    check("uniform multiplier 0.75 reproduces original weights", W0, w[0])
    check("uniform multiplier 1.25 reproduces original weights", W0, w[-1])
    check("tie handling: equal scores share a rank", [1, 2, 2, 4], competition_rank(np.array([5.0, 4.0, 4.0, 3.0]))[0])
    # closed-form minimum of the choke - valve(alt) difference before normalisation
    d = scenario_scores("alternative")[:, I_CHOKE] - scenario_scores("alternative")[:, I_VALVE]
    analytic_min = (W0 * np.where(d > 0, 0.75, 1.25) * d).sum() / (W0 * np.where(d > 0, 0.75, 1.25)).sum()
    numeric_min = (weighted_totals(w, scenario_scores("alternative"))[:, I_CHOKE]
                   - weighted_totals(w, scenario_scores("alternative"))[:, I_VALVE]).min()
    check("minimum choke - valve(alt) difference: closed form vs enumeration", analytic_min, numeric_min)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------------------
def run_enumeration():
    """Score and rank all five applications for each of the 512 weight combinations, in both scenarios."""
    mult, w = weight_combinations(*A.v(A.STUDY3, "weight_multipliers"))
    frames, summary = [], {}
    for scen in ("original", "alternative"):
        s = scenario_scores(scen)
        totals = weighted_totals(w, s)
        ranks = competition_rank(totals)
        df = pd.DataFrame({"scenario": scen, "combination": np.arange(len(w))})
        for i, c in enumerate(CRIT):
            df[f"mult[{c}]"] = mult[:, i]
        for i, c in enumerate(CRIT):
            df[f"w[{c}]"] = w[:, i]
        for j, a in enumerate(APPS):
            df[f"score[{a}]"] = totals[:, j]
        for j, a in enumerate(APPS):
            df[f"rank[{a}]"] = ranks[:, j]
        df["has_tie"] = [len(set(r)) < len(r) for r in ranks]
        frames.append(df)
        summary[scen] = (totals, ranks, w, mult)
    return pd.concat(frames, ignore_index=True), summary


def score_ranges(summary) -> pd.DataFrame:
    """Lowest and highest weighted score, and best and worst rank, of each application over the 512 combinations."""
    rows = []
    for scen, (totals, ranks, w, _) in summary.items():
        base = weighted_totals(W0, scenario_scores(scen))[0]
        for j, a in enumerate(APPS):
            rows.append({"scenario": scen, "application": a, "original_weights_score": base[j],
                         "min_score": totals[:, j].min(), "max_score": totals[:, j].max(),
                         "best_rank": int(ranks[:, j].min()), "worst_rank": int(ranks[:, j].max())})
    return pd.DataFrame(rows)


def rank_frequencies(summary) -> pd.DataFrame:
    """How many of the 512 combinations put each application at each rank (a count, not a probability)."""
    rows = []
    for scen, (totals, ranks, _, _) in summary.items():
        n = len(ranks)
        for j, a in enumerate(APPS):
            for r in range(1, len(APPS) + 1):
                c = int((ranks[:, j] == r).sum())
                rows.append({"scenario": scen, "application": a, "rank": r, "count": c, "share_of_tested_combinations": c / n})
    return pd.DataFrame(rows)


def pairwise(summary) -> pd.DataFrame:
    """Score differences for every ordered pair in the original-weights order."""
    rows = []
    for scen, (totals, _, _, _) in summary.items():
        base = weighted_totals(W0, scenario_scores(scen))[0]
        for j, k in itertools.combinations(range(len(APPS)), 2):
            hi, lo = (j, k) if base[j] >= base[k] else (k, j)
            d = totals[:, hi] - totals[:, lo]
            rows.append({"scenario": scen, "leader_at_original_weights": APPS[hi], "other": APPS[lo],
                         "difference_at_original_weights": base[hi] - base[lo],
                         "min_difference": d.min(), "max_difference": d.max(),
                         "combinations_leader_ahead": int((d > TOL).sum()),
                         "combinations_tied": int((np.abs(d) <= TOL).sum()),
                         "combinations_order_reversed": int((d < -TOL).sum())})
    return pd.DataFrame(rows)


def criterion_effect_on_choke_minus_valve(summary) -> pd.DataFrame:
    """Mean choke - valve difference when a criterion's multiplier is low vs high."""
    rows = []
    lo, hi = A.v(A.STUDY3, "weight_multipliers")
    for scen, (totals, _, _, mult) in summary.items():
        d = totals[:, I_CHOKE] - totals[:, I_VALVE]
        s = scenario_scores(scen)
        for i, c in enumerate(CRIT):
            rows.append({"scenario": scen, "criterion": c,
                         "score_choke": s[i, I_CHOKE], "score_valve": s[i, I_VALVE],
                         "mean_difference_multiplier_low": d[mult[:, i] == lo].mean(),
                         "mean_difference_multiplier_high": d[mult[:, i] == hi].mean(),
                         "effect_high_minus_low": d[mult[:, i] == hi].mean() - d[mult[:, i] == lo].mean()})
    return pd.DataFrame(rows)


def bound_sweep() -> pd.DataFrame:
    """Smallest choke - valve and pump - runner-up differences as the +/- bound grows."""
    start, stop, step = A.v(A.STUDY3, "bound_sweep")
    rows = []
    for delta in np.round(np.arange(start, stop + step / 2, step), 4):
        _, w = weight_combinations(1 - delta, 1 + delta)
        for scen in ("original", "alternative"):
            t = weighted_totals(w, scenario_scores(scen))
            ranks = competition_rank(t)
            others = np.delete(t, I_PUMP, axis=1)
            rows.append({"scenario": scen, "bound": delta,
                         "min_choke_minus_valve": (t[:, I_CHOKE] - t[:, I_VALVE]).min(),
                         "min_pump_minus_best_other": (t[:, I_PUMP] - others.max(axis=1)).min(),
                         "combinations_valve_above_choke": int(((t[:, I_VALVE] - t[:, I_CHOKE]) > TOL).sum()),
                         "combinations_pump_not_sole_first": int(
                             (~((ranks[:, I_PUMP] == 1) & ((ranks == 1).sum(axis=1) == 1))).sum()),
                         "distinct_rank_orders": len({tuple(r) for r in ranks})})
    return pd.DataFrame(rows)


def one_at_a_time_scores() -> pd.DataFrame:
    """Change one score by +/-1 (within 1-5), keep the original weights."""
    step = A.v(A.STUDY3, "score_step")
    rows = []
    for scen in ("original", "alternative"):
        s0 = scenario_scores(scen)
        base_rank = competition_rank(weighted_totals(W0, s0))[0]
        for i, c in enumerate(CRIT):
            for j, a in enumerate(APPS):
                for ds in (-step, step):
                    new = s0[i, j] + ds
                    if not 1 <= new <= 5:
                        continue
                    s = s0.copy()
                    s[i, j] = new
                    t = weighted_totals(W0, s)[0]
                    r = competition_rank(t)[0]
                    diff = t[I_CHOKE] - t[I_VALVE]
                    rows.append({"scenario": scen, "criterion": c, "application": a, "score_change": ds,
                                 "new_score": new, "new_total": t[j],
                                 "ranking": " > ".join(f"{APPS[k]} ({r[k]})" for k in np.argsort(-t)),
                                 "ranking_changed": bool((r != base_rank).any()),
                                 "top_ranked": ", ".join(APPS[k] for k in np.where(r == 1)[0]),
                                 "choke_minus_valve": diff,
                                 "choke_vs_valve": "tied" if abs(diff) <= TOL else ("choke ahead" if diff > 0 else "valve ahead")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def fig_rank_heatmap(freq: pd.DataFrame):
    """Fig 3.1: number of weight combinations in which each application holds each rank."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True, constrained_layout=True)
    titles = {"original": "(a) Original screening matrix", "alternative": "(b) Valve replacement-frequency score 4"}
    for ax, scen in zip(axes, ("original", "alternative")):
        m = freq[freq.scenario == scen].pivot(index="application", columns="rank", values="count").loc[APPS]
        im = ax.imshow(m.values, cmap=S.SEQ, vmin=0, vmax=512, aspect="auto")
        for y in range(m.shape[0]):
            for x in range(m.shape[1]):
                val = int(m.values[y, x])
                if val:
                    ax.text(x, y, f"{val}", ha="center", va="center", fontsize=9,
                            color="white" if val > 300 else S.INK)
        ax.set_xticks(range(5), [str(r) for r in range(1, 6)])
        ax.set_yticks(range(5), APPS)
        ax.set_xlabel("Rank position")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        S.panel_label(ax, titles[scen])
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Weight combinations (of 512)")
    cb.outline.set_visible(False)
    S.save(fig, FIG / "fig3_1_ranking_frequency_heatmap")


def fig_score_ranges(ranges: pd.DataFrame):
    """Fig 3.2: score at the original weights and its range over the 512 combinations."""
    fig, ax = plt.subplots(figsize=(6.4, 3.3), constrained_layout=True)
    y = np.arange(len(APPS))[::-1]
    orig = ranges[ranges.scenario == "original"].set_index("application").loc[APPS]
    alt = ranges[ranges.scenario == "alternative"].set_index("application").loc[APPS]
    ax.hlines(y, orig.min_score, orig.max_score, color=S.BLUE, lw=5, alpha=0.35, capstyle="round")
    ax.plot(orig.original_weights_score, y, "o", color=S.BLUE, ms=6, label="Original matrix: score at original weights")
    for yi, (lo, hi) in zip(y, zip(orig.min_score, orig.max_score)):
        ax.text(lo - 0.02, yi, f"{lo:.2f}", ha="right", va="center", fontsize=8.5, color=S.INK2)
        ax.text(hi + 0.02, yi, f"{hi:.2f}", ha="left", va="center", fontsize=8.5, color=S.INK2)
    yv = y[I_VALVE] - 0.32
    a = alt.loc[APPS[I_VALVE]]
    ax.hlines(yv, a.min_score, a.max_score, color=S.ORANGE, lw=5, alpha=0.35, capstyle="round")
    ax.plot(a.original_weights_score, yv, "s", color=S.ORANGE, ms=5.5, label="Valve, replacement-frequency score 4")
    ax.text(a.min_score - 0.02, yv, f"{a.min_score:.2f}", ha="right", va="center", fontsize=8.5, color=S.INK2)
    ax.text(a.max_score + 0.02, yv, f"{a.max_score:.2f}", ha="left", va="center", fontsize=8.5, color=S.INK2)
    ax.plot([], [], color=S.MUTED, lw=5, alpha=0.5, label="Range over 512 weight combinations (±25 %)")
    ax.set_yticks(y, APPS)
    ax.set_ylim(-0.75, len(APPS) - 0.5)
    ax.set_xlim(3.35, 4.95)
    ax.set_xlabel("Weighted score (1–5)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1)
    S.save(fig, FIG / "fig3_2_weighted_score_ranges")


def fig_bound_sweep(sweep: pd.DataFrame):
    """Fig 3.3: smallest score difference between key pairs as the weight bound grows from 1 % to 50 %."""
    fig, ax = plt.subplots(figsize=(6.0, 3.3), constrained_layout=True)
    alt = sweep[sweep.scenario == "alternative"]
    orig = sweep[sweep.scenario == "original"]
    ax.axhline(0, color=S.INK2, lw=0.8)
    ax.plot(100 * alt.bound, alt.min_choke_minus_valve, color=S.ORANGE, label="Choke − valve (replacement-frequency score 4)")
    ax.plot(100 * orig.bound, orig.min_choke_minus_valve, color=S.BLUE, label="Choke − valve (original matrix)")
    ax.plot(100 * orig.bound, orig.min_pump_minus_best_other, color=S.AQUA, label="Slurry pump − best other application")
    ax.axvline(25, color=S.MUTED, lw=0.8, ls="--")
    ax.text(25.6, ax.get_ylim()[1] * 0.93, "tested bound ±25 %", fontsize=8.5, color=S.INK2, va="top")
    ax.set_xlabel("Bound on each weight multiplier (± %)")
    ax.set_ylabel("Smallest score difference\nover all 512 combinations")
    ax.set_xlim(0, 50)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left")
    S.save(fig, FIG / "fig3_3_pairwise_difference_vs_bound")


# --------------------------------------------------------------------------------------
def first_bound_below_zero(sweep, scen, col):
    """Smallest tested bound at which the given score difference turns negative (order reversed); None if never."""
    s = sweep[(sweep.scenario == scen) & (sweep[col] < -TOL)]
    return None if s.empty else float(s.bound.min())


def main():
    family = S.apply_style()
    DATA.mkdir(parents=True, exist_ok=True)
    # record the exact inputs used next to the results
    A.export_assumptions(OUT, "study3")

    # 1. analytical tests first; the script stops here if the model is wrong
    val = validate()
    val.to_csv(DATA / "validation_tests.csv", index=False)

    # 2. enumeration and the tables derived from it, saved as CSV
    evaluations, summary = run_enumeration()
    evaluations.to_csv(DATA / "all_1024_evaluations.csv", index=False, float_format="%.6f")
    ranges = score_ranges(summary)
    ranges.to_csv(DATA / "score_ranges.csv", index=False, float_format="%.6f")
    freq = rank_frequencies(summary)
    freq.to_csv(DATA / "ranking_frequencies.csv", index=False, float_format="%.6f")
    pw = pairwise(summary)
    pw.to_csv(DATA / "pairwise_differences.csv", index=False, float_format="%.6f")
    eff = criterion_effect_on_choke_minus_valve(summary)
    eff.to_csv(DATA / "criterion_effect_choke_vs_valve.csv", index=False, float_format="%.6f")
    sweep = bound_sweep()
    sweep.to_csv(DATA / "bound_sweep.csv", index=False, float_format="%.6f")
    oat = one_at_a_time_scores()
    oat.to_csv(DATA / "one_at_a_time_score_sensitivity.csv", index=False, float_format="%.6f")

    # 3. figures
    fig_rank_heatmap(freq)
    fig_score_ranges(ranges)
    fig_bound_sweep(sweep)

    # analytic rank-reversal bound for choke vs valve(alt): sum_pos(1-x) = sum_neg(1+x)
    d = scenario_scores("alternative")[:, I_CHOKE] - scenario_scores("alternative")[:, I_VALVE]
    pos, neg = (W0 * d)[d > 0].sum(), -(W0 * d)[d < 0].sum()
    # 4. headline numbers quoted in the report text, saved as key_results.json
    key = {
        "font_family": family,
        "evaluations": int(len(evaluations)),
        "validation_tests_passed": int(val.passed.sum()),
        "validation_tests_total": int(len(val)),
        "combinations_with_any_tie": {s: int(evaluations[evaluations.scenario == s].has_tie.sum()) for s in summary},
        "distinct_rank_orders": {s: len({tuple(r) for r in summary[s][1]}) for s in summary},
        "analytic_bound_choke_valve_alt_reversal": float((pos - neg) / (pos + neg)),
        "first_tested_bound_valve_alt_overtakes_choke": first_bound_below_zero(sweep, "alternative", "min_choke_minus_valve"),
        "first_tested_bound_valve_orig_overtakes_choke": first_bound_below_zero(sweep, "original", "min_choke_minus_valve"),
        "first_tested_bound_pump_loses_first": first_bound_below_zero(sweep, "original", "min_pump_minus_best_other"),
        "oat_cases": int(len(oat)),
        "oat_cases_ranking_changed": {s: int(oat[oat.scenario == s].ranking_changed.sum()) for s in summary},
        "oat_cases_pump_not_sole_top": {s: int((oat[oat.scenario == s].top_ranked != APPS[I_PUMP]).sum()) for s in summary},
        "oat_choke_vs_valve": {s: oat[oat.scenario == s].choke_vs_valve.value_counts().to_dict() for s in summary},
    }
    with open(DATA / "key_results.json", "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2)

    # 5. console summary
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("== validation =="); print(val.to_string(index=False))
    print("== score ranges =="); print(ranges.round(4).to_string(index=False))
    print("== rank counts ==")
    print(freq.pivot_table(index=["scenario", "application"], columns="rank", values="count").astype(int).to_string())
    print("== pairwise =="); print(pw.round(4).to_string(index=False))
    print("== criterion effect on choke - valve =="); print(eff.round(4).to_string(index=False))
    print("== key =="); print(json.dumps(key, indent=2))
    print("== OAT cases where ranking changed ==")
    print(oat[oat.ranking_changed][["scenario", "criterion", "application", "score_change", "top_ranked", "choke_vs_valve"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
