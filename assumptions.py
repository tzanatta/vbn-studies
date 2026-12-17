"""Shared input assumptions for the three VBN computational studies.

Every numerical input is tagged with one of three classifications:

    REPORT  - value taken from the project report: screening
              weights and scores, and the two illustrative price/lifetime cases of Table 6.
    ILLUS   - illustrative scenario assumption. Not measured, not supplied by VBN or
              by any stakeholder. Chosen only to span a plausible range.
    METHOD  - numerical/method setting (grid resolution, sensitivity bound).

All monetary values are NORMALISED units with the conventional component price
P0 = 100. They are not SEK, EUR, VBN prices, VBN costs or forecasts.

Nothing in this file is a measured Vibenite lifetime, an actual component price,
a manufacturing cost, an installed population or a customer demand figure.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPORT = "report value"
ILLUS = "illustrative scenario assumption"
METHOD = "method setting"


def _p(value, classification, note):
    """One input: its value, where it comes from (REPORT / ILLUS / METHOD) and a note on what it means."""
    return {"value": value, "classification": classification, "note": note}


# --------------------------------------------------------------------------------------
# Common
# --------------------------------------------------------------------------------------
COMMON = {
    "P0": _p(100.0, ILLUS, "Conventional component price, normalisation basis (all money is relative to this)."),
    "baseline_life_months": _p([3.0, 6.0, 12.0], ILLUS,
                               "Incumbent REPLACEMENT interval L0. Not the 1-12 month REPAIR interval "
                               "reported by Alnab; repair and replacement intervals are kept distinct."),
    "baseline_life_reference": _p(6.0, ILLUS, "Reference L0 used in single-scenario figures."),
}

# The two illustrative cases of report Table 6 (price multiplier, lifetime multiplier).
CASES = {
    "pump": {
        "label": "Reinforced pump component",
        "price_multiplier": _p(1.30, REPORT, "Table 6: complete reinforced wear component price / incumbent price."),
        "life_multiplier": _p(1.50, REPORT, "Table 6: illustrative development target, not a measured Vibenite lifetime."),
    },
    "valve": {
        "label": "Control-valve trim",
        "price_multiplier": _p(1.50, REPORT, "Table 6: equivalent replacement trim price / incumbent price."),
        "life_multiplier": _p(2.00, REPORT, "Table 6: illustrative development target, not a measured Vibenite lifetime."),
    },
}

# --------------------------------------------------------------------------------------
# Study 1 - customer lifecycle economics
# --------------------------------------------------------------------------------------
STUDY1 = {
    "price_multiplier_range": _p([1.0, 3.0], ILLUS, "Alternative price / conventional price."),
    "life_multiplier_range": _p([1.0, 4.0], ILLUS, "Alternative life / conventional life."),
    "grid_step_fine": _p(0.01, METHOD, "Multiplier step used for heatmaps (not exported)."),
    "grid_step_export": _p(0.25, METHOD, "Multiplier step of the exported full-factorial CSV."),
    "maintenance_cost_per_replacement": _p([0.0, 25.0, 50.0], ILLUS,
                                           "M: maintenance and installation cost per replacement "
                                           "(0 %, 25 %, 50 % of P0). Same for incumbent and alternative."),
    "production_loss_per_replacement": _p([0.0, 50.0, 100.0], ILLUS,
                                          "D: INCREMENTAL production loss per replacement (0 %, 50 %, 100 % of P0). "
                                          "D = 0 represents replacement inside an already planned shutdown. "
                                          "Maintenance duration and spare-part lead time are NOT converted into D."),
    "qualification_investment": _p([0.0, 25.0, 50.0, 100.0], ILLUS,
                                   "K: additional initial qualification/adoption investment per component position."),
    "horizon_years": _p(5, ILLUS, "T: evaluation horizon."),
    "discount_rates": _p([0.0, 0.05, 0.10], ILLUS, "r: annual discount rate."),
    # reference scenario for single-scenario figures
    "ref_maintenance": _p(25.0, ILLUS, "Reference M for figures."),
    "ref_investment": _p(50.0, ILLUS, "Reference K for figures."),
    "ref_discount_rate": _p(0.05, ILLUS, "Reference r for figures."),
}

# --------------------------------------------------------------------------------------
# Study 2 - commercial feasibility for VBN
# --------------------------------------------------------------------------------------
STUDY2 = {
    "installed_positions_range": _p([10.0, 1000.0], ILLUS, "N: eligible installed component positions."),
    "installed_positions_grid": _p([10, 50, 100, 250, 500, 1000], ILLUS, "N values in the exported grid."),
    "installed_positions_reference": _p(250.0, ILLUS, "Reference N for fixed-population figures."),
    "adoption_share": _p([0.10, 0.25, 0.50], ILLUS, "a: adopted share of eligible positions."),
    "adoption_share_reference": _p(0.25, ILLUS, "Reference a."),
    "life_multiplier_range": _p([1.0, 4.0], ILLUS, "L1/L0."),
    "life_multiplier_grid": _p([1.0, 1.5, 2.0, 3.0, 4.0], ILLUS, "L1/L0 values in the exported grid."),
    "variable_cost_range": _p([30.0, 250.0], ILLUS, "cv: VBN variable manufacturing and finishing cost per unit."),
    "variable_cost_grid": _p([30.0, 60.0, 100.0, 150.0, 250.0], ILLUS, "cv values in the exported grid."),
    "development_expenditure_range": _p([0.0, 30000.0], ILLUS, "F: non-recurring development and qualification expenditure borne by VBN."),
    "development_expenditure_grid": _p([0.0, 5000.0, 10000.0, 30000.0], ILLUS, "F values in the exported grid."),
    "development_expenditure_reference": _p(10000.0, ILLUS, "Reference F."),
    "recovery_period_years": _p([1.0, 3.0, 5.0], ILLUS, "H: target development-cost recovery period (undiscounted)."),
    "recovery_period_reference": _p(3.0, ILLUS, "Reference H."),
    "channel_cost_per_unit": _p([0.0, 20.0, 50.0], ILLUS,
                                "B_channel: downstream OEM/supplier integration, distribution and margin per unit."),
    "channel_cost_reference": _p(20.0, ILLUS, "Reference B_channel."),
    "annual_fixed_cost": _p(0.0, ILLUS, "Av: additional annual fixed expenditure (zero in the base case)."),
    "maintenance_cost_incumbent": _p(0.0, ILLUS, "M0. Base case: parts-only comparison, as in report Table 6."),
    "maintenance_cost_alternative": _p(0.0, ILLUS, "M1."),
    "production_loss_incumbent": _p(0.0, ILLUS, "D0."),
    "production_loss_alternative": _p(0.0, ILLUS, "D1."),
    "cost_scenarios": _p(
        {"parts only": [0.0, 0.0], "with maintenance": [25.0, 0.0], "with maintenance and incremental loss": [25.0, 50.0]},
        ILLUS, "[M, D] per replacement, identical for incumbent and alternative."),
}

# Application-specific structure of Study 2.
#   valve: VBN supplies the complete equivalent trim part; B = B_channel.
#   pump : VBN supplies only the insert. The end user buys the COMPLETE reinforced
#          cast component from the OEM. The OEM still has to cast, finish and sell the
#          host component, so B = B_host + B_channel, where B_host is the part of the
#          end-user price retained by the OEM for the host casting.
APPLICATIONS = {
    "valve": {
        "label": "Control-valve trim (equivalent replacement part)",
        "short": "Valve trim",
        "host_component_amount": _p(0.0, ILLUS, "B_host: none, VBN supplies the complete trim part."),
        "variable_cost_reference": _p(100.0, ILLUS, "Reference cv for a complete trim part."),
    },
    "pump": {
        "label": "Slurry-pump wear component (VBN supplies the insert)",
        "short": "Pump insert",
        "host_component_amount": _p(100.0, ILLUS,
                                    "B_host: amount of the end-user price retained by the OEM for the host casting. "
                                    "Set equal to the conventional component price P0, i.e. the reinforced casting "
                                    "is assumed to cost the OEM as much as the conventional one."),
        "variable_cost_reference": _p(30.0, ILLUS, "Reference cv for the insert only (lower end of the swept range)."),
    },
}

# --------------------------------------------------------------------------------------
# Study 3 - screening robustness
# --------------------------------------------------------------------------------------
# Criteria and applications of the screening matrix, in the order of report Table 2.
CRITERIA = [
    "Wear severity",
    "Replacement frequency",
    "Manufacturing fit",
    "Localised AM benefit",
    "Gap in existing solutions",
    "Maintenance and customer value",
    "Market potential",
    "Customer accessibility",
    "Ease of adoption",
]
APPLICATION_NAMES = ["Slurry pump", "Hydrocyclone", "Pipeline elbow", "Choke internals", "Other valve internals"]

STUDY3 = {
    "weights": _p([0.15, 0.10, 0.10, 0.15, 0.10, 0.15, 0.10, 0.075, 0.075], REPORT, "Table 2 weights."),
    "scores": _p([
        [5, 5, 4, 5, 4],
        [5, 4, 4, 4, 3],
        [4, 5, 3, 5, 5],
        [5, 5, 4, 5, 5],
        [4, 4, 3, 3, 3],
        [5, 4, 4, 5, 4],
        [5, 4, 5, 3, 4],
        [4, 4, 3, 2, 3],
        [4, 4, 3, 2, 2],
    ], REPORT, "Table 2 scores, one row per criterion; columns pump, cyclone, elbow, choke, valve."),
    "expected_totals": _p([4.65, 4.40, 3.75, 4.05, 3.825], REPORT, "Unrounded weighted totals of Table 2."),
    "alternative_valve_replacement_frequency": _p(4, REPORT, "Table 4 scenario: valve replacement-frequency score 3 -> 4."),
    "expected_alternative_valve_total": _p(3.925, REPORT, "Unrounded valve total in the alternative scenario."),
    "weight_multipliers": _p([0.75, 1.25], METHOD, "Each weight is multiplied by 0.75 or 1.25, then all weights are renormalised."),
    "bound_sweep": _p([0.01, 0.50, 0.01], METHOD, "Additional sweep of the +/- bound (start, stop, step) to find rank-reversal thresholds."),
    "tie_tolerance": _p(1e-9, METHOD, "Scores closer than this are treated as tied."),
    "score_step": _p(1, METHOD, "One-at-a-time score test: each score changed by +/-1 within the 1-5 scale."),
}


def v(section: dict, key: str):
    """Value of a parameter."""
    return section[key]["value"]


def _flatten():
    """All inputs as flat rows (study, parameter, value, classification, note) for export."""
    rows = []

    def add(study, name, entry):
        rows.append({"study": study, "parameter": name, "value": json.dumps(entry["value"]),
                     "classification": entry["classification"], "note": entry["note"]})

    for name, e in COMMON.items():
        add("common", name, e)
    for case, d in CASES.items():
        for name, e in d.items():
            if isinstance(e, dict):
                add("common", f"case.{case}.{name}", e)
    for name, e in STUDY1.items():
        add("study1", name, e)
    for name, e in STUDY2.items():
        add("study2", name, e)
    for app, d in APPLICATIONS.items():
        for name, e in d.items():
            if isinstance(e, dict):
                add("study2", f"application.{app}.{name}", e)
    for name, e in STUDY3.items():
        add("study3", name, e)
    add("study3", "criteria", _p(CRITERIA, REPORT, "Table 2 criteria, in order."))
    add("study3", "applications", _p(APPLICATION_NAMES, REPORT, "Table 2 applications, in order."))
    return rows


def export_assumptions(outdir: Path, study: str | None = None) -> None:
    """Write the complete input assumptions (CSV and JSON) next to a study's results."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in _flatten() if study is None or r["study"] in ("common", study)]
    with open(outdir / "input_assumptions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(outdir / "input_assumptions.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    export_assumptions(Path(__file__).resolve().parent / "results")
    print("Exported", len(_flatten()), "assumptions")
