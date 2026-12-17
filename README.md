# VBN Components – computational market-entry assessment

Three reproducible Python studies for a university project on market-entry opportunities for
Vibenite (Uppsala University, Industrial Development Project). "Report" below means the
project report these studies were written for.

The studies establish **economic acceptance conditions** and test the **robustness of the
application ranking**. They do not forecast VBN's financial performance.

| Study | Script | Report appendix | Question |
|---|---|---|---|
| 1 | `customer_lifecycle_economics.py` | D.4 | When does adopting Vibenite pay off for an industrial customer? |
| 2 | `vbn_commercial_feasibility.py` | D.5 | Under which prices, costs and volumes can both VBN and the customer benefit? |
| 3 | `screening_robustness.py` | E.1 | Does the application ranking survive changes to the screening weights? |

This repository holds the code only. Results and figures are not stored here; running the
scripts writes them to a local `results/` folder.

## Where the inputs and equations come from

| Used in the code | Source |
|---|---|
| Screening weights and scores (9 criteria, 5 applications) | Report Table 2 |
| Alternative scenario: valve replacement-frequency score 3 → 4 | Report Table 4 |
| Pump case (1.30× price, 1.50× life) and valve-trim case (1.50× price, 2.00× life) | Report Table 6; illustrative development targets, not measured lifetimes |
| Weighted score, `S_j = Σ w_i s_ij` | Report equation 1 |
| Annual replacement expenditure, `C = (12/L)(P + M + D)` | Report equation 2 |
| Steady-state annual demand, `Q = 12 N a / L1` | Report equation 3 |
| Annual contribution, `G = Q (pv − cv)` | Report equation 4 |
| Annualised component expenditure table, used as a test case | Report Table D.1 |
| NPV, annuity factor, discounted payback | Standard discounted cash-flow formulas |
| Price ceiling, supplier price floor, minimum life multiplier, minimum installed population | Derived in this project from equations 2 and 3; closed forms are stated in the function docstrings |
| Every other number (baseline lives, maintenance cost, production loss, investment, discount rates, installed positions, adoption share, variable cost, development expenditure, recovery period, channel and host amounts) | Illustrative scenario assumptions chosen to span a plausible range; not measured and not supplied by VBN or any stakeholder |
| ±25 % weight bound, grid steps, tie tolerance | Method settings |

Each input in `assumptions.py` carries one of three tags (report value, illustrative scenario
assumption, method setting) and a note saying what it represents.

## Files

```
assumptions.py                     shared inputs, each tagged report value / illustrative assumption / method setting
plotstyle.py                       shared figure style
customer_lifecycle_economics.py    Study 1
vbn_commercial_feasibility.py      Study 2
screening_robustness.py            Study 3
run_all.sh                         runs the three scripts
```

Written locally when the scripts run (not stored in this repository):

```
results/<study>/input_assumptions.csv|json   complete inputs used by that study
results/<study>/data/              raw CSV results, validation_tests.csv, key_results.json
results/<study>/figures/           every figure as PNG (400 DPI) and SVG
```

## How to reproduce

Requires Python 3.10+ with NumPy, pandas and Matplotlib (run here with NumPy 2.5.5,
pandas 3.1.2, Matplotlib 3.11.2).

```bash
python3 -m venv ~/venvs/vbn
~/venvs/vbn/bin/pip install numpy pandas matplotlib
bash run_all.sh ~/venvs/vbn/bin/python        # all three studies
bash run_all.sh ~/venvs/vbn/bin/python 2      # only Study 2
```

Each script is also directly executable (`python screening_robustness.py`) from this folder.
The studies are deterministic: there are no random numbers and no probability distributions,
so repeated runs give identical CSV files.

Each script first runs its analytical test cases and stops with an error if one fails. The
test results are written to `results/<study>/data/validation_tests.csv`.

To change an input, edit `assumptions.py` and run again. Nothing is hard-coded in the scripts
except the analytical test cases.

## What the numbers are, and are not

- All money is **normalised**: the conventional component price is `P0 = 100`. Nothing is in
  SEK or EUR.
- Only two kinds of input come from the report: the Table 2 screening weights and scores, and
  the two illustrative price/lifetime cases of Table 6 (pump 1.30× price and 1.50× life; valve
  trim 1.50× price and 2.00× life). Every other number is an **illustrative scenario
  assumption** and is labelled so in `assumptions.py` and in `input_assumptions.csv`.
- No measured Vibenite lifetime, actual component price, manufacturing cost, installed
  population or customer demand is used, because none was available to the project.
- The laboratory result of roughly ten times the erosion resistance of high-chromium cast iron
  is **not** converted into a service-life multiplier. Service life is a swept variable.
- `L` is always a **replacement** interval. The 1–12 month figure from the Alnab interview is a
  **repair** interval and is not used as an input.
- `D` is an **incremental production loss per replacement**. The half-day servicing time and the
  four-week spare-part lead time from the Alnab interview are not converted into `D`.
- Shares of tested combinations in Study 3 are properties of the test design, not probabilities.

## Fonts

Figures use Times New Roman when the font files are found (on WSL they are read from
`/mnt/c/Windows/Fonts`), otherwise Liberation Serif, which has the same metrics.
