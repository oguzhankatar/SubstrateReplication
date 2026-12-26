<div align="center">

# SubstrateReplication

**Shared variability and independent replication for devices on common substrates: variance components, sample sizes and the coverage of intervals for the input importance of a neural network**

[![Code: MIT](https://img.shields.io/badge/Code-MIT-1D3557.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-1D3557.svg)](LICENSE-DATA)
[![Python 3.12](https://img.shields.io/badge/python-3.12-1D3557.svg)](https://www.python.org/)
[![NumPy and SciPy](https://img.shields.io/badge/depends-NumPy%20%C2%B7%20SciPy%20%C2%B7%20pandas-B8322A.svg)](https://numpy.org/)
[![Tests](https://github.com/oguzhankatar/SubstrateReplication/actions/workflows/tests.yml/badge.svg)](https://github.com/oguzhankatar/SubstrateReplication/actions/workflows/tests.yml)

[Overview](#overview) · [Results](#results) · [Installation](#installation) · [Quick start](#quick-start) ·
[Data](#data) · [Reproducing the results](#reproducing-the-results) · [Checks](#checks)

</div>

---

Several solar cells or transistors are usually made on one substrate, wafer or die. They share its processing, so their
values are correlated and the number of devices overstates the number of independent replicates. This repository contains
the programs and the stored results of an analysis of public records of perovskite solar cells from two laboratories and
of silicon quantum-dot arrays on one 300 mm wafer:

1. **Variance components.** The variance of the power conversion efficiency (PCE) within a day or batch is divided into
   parts between substrates, between coupons of a substrate and between cells. The estimator uses half mean squared
   differences between pairs of cells, with delete-one-unit jackknife intervals.
2. **Sample size and rejection rates.** The components give the number of substrates per arm that detects a chosen gain
   with a chosen power. Resampling of real cells gives the rate at which tests that count cells find a difference
   between groups of the same recipe.
3. **Units for a neural network.** A one-dimensional convolutional network predicts the PCE from in situ luminescence
   signals. It is scored on new cells, new films and new days, and the coverage of intervals for the importance of its
   inputs is measured with cells and with film means as units.

## Overview

| Path | Content |
|:--|:--|
| [`analysis/SPEC.md`](analysis/SPEC.md) | definitions of all quantities and their ids |
| `analysis/program1/`, `analysis/program2/` | two separately written programs for the same definitions |
| `analysis/results/` | results of both programs; `extra/` holds the items R1 to R11, `coverage/` a simulated coverage |
| `analysis/network/` | signals, network, scores, importance, checks and coverage; `second_program/` recalculates them from the stored predictions and importance values |
| `analysis/network/run1/`, `run2/` | results of two complete trainings with the same seeds; `extra1/`, `extra2/` hold the items N1 to N6 |
| `source_data/` | source data as CSV files and the scripts that write them |
| `calculator/` | number of substrates from a first series, as a script and as a spreadsheet |
| `tools/` | reading of the public records, tolerances for the comparison of results |
| `tests/` | tests that need no raw data |

The tables in `analysis/results/` have the columns `id,value,mc_se`; `mc_se` is the standard error of a simulated value and
is empty for a calculated one. An id joins the data set (`A2`, `A1`, `B`), the fill factor filter (`F1`: 20 to 90%, `F2`:
40 to 82%), the scan direction (`f`, `b`, `m`) and the quantity, for example `A2_F1_f.S_4x1`. `R10_repeat.csv` has a
further column `program`. In `source_data/csv/alarm.csv`, the set `L` stands for 16 cells of one day (`SPEC.md`, section 8).

## Results

Substrates per arm for a gain of one percentage point in PCE (two-sided *t*-test on substrate means, 5% level, 80% power)
with 95% intervals:

| Data | Fill factor | Cells per substrate | Correlation of two cells | Substrates per arm | Cells treated as independent |
|:--|:--:|:--|:--:|:--:|:--:|
| Laboratory A, set 2 | 20 to 90% | 4 on four coupons | 0.26 (0.09 to 0.42) | 46 (30 to 73) | 26 |
| Laboratory A, set 1 | 20 to 90% | 4 on four coupons | 0.13 (0.04 to 0.21) | 26 (20 to 34) | 18 |
| Laboratory B | 20 to 90% | 6 | 0.34 (0.13 to 0.53) | 104 (65 to 168) | 38 |
| Laboratory B | 40 to 82% | 6 | 0.54 (0.34 to 0.69) | 75 (48 to 116) | 20 |

* **Network score.** The coefficient of determination within a day is 0.36 (0.18 to 0.54) for new cells of known films,
  0.26 (0.12 to 0.41) for new films and 0.17 (0.06 to 0.28) for new days.
* **Coverage.** When 100 cells come from four films, a nominal 95% interval that counts cells contains the mean difference
  in importance between two input channels over all 118 films in 45% (36 to 54) of the draws, and an interval from the
  four film means in 94%.
* **Silicon wafer.** The correlation of two devices of one die is 0.48 for the measured threshold voltages and
  0.15 (0.00 to 0.30) after a quadratic trend over the wafer has been removed.

## Installation

```bash
git clone https://github.com/oguzhankatar/SubstrateReplication.git
cd SubstrateReplication
pip install -r requirements.txt
```

The network scripts use Python 3.11 and `requirements-network.txt`. No graphics card is needed.

## Quick start

```bash
python tests/run_tests.py
python calculator/substrate_calculator.py --data calculator/example_series.csv --gain 1
```

The calculator reads a table with one row per cell (`batch`, `substrate`, `cell`, `value`, optionally `coupon`) and returns the
variance components, the correlation of two cells and the number of substrates per arm.
`calculator/Substrate_Calculator.xlsx` does the same calculation in a spreadsheet.

## Data

The raw records are not part of the repository. [`DATA.md`](DATA.md) lists the place, the way to obtain and the SHA-256 of
every input file.

| Data | Record | License |
|:--|:--|:--|
| Laboratory A, set 2 | [10.5281/zenodo.14609789](https://doi.org/10.5281/zenodo.14609789) | CC BY 4.0 |
| Laboratory A, set 1 | [10.5281/zenodo.7503391](https://doi.org/10.5281/zenodo.7503391) | CC BY 4.0 |
| Laboratory B | supporting data of [10.1021/acsenergylett.2c00463](https://doi.org/10.1021/acsenergylett.2c00463) | CC BY-NC 4.0 |
| Silicon wafer | [10.5281/zenodo.10601293](https://doi.org/10.5281/zenodo.10601293) | CC BY 4.0 |

For laboratory B, the repository holds estimates and summaries of batches with at least two substrates and no values of
single cells or substrates.

## Reproducing the results

`python reproduce.py <step> [--out run] [--jobs 4]`. The stored results are never changed; a new run is written to the
folder `--out`.

| Step | Action | Needs | Time |
|:--|:--|:--|:--|
| `tests` | checksums, comparison of the stored results, estimator, sample size, calculator | – | 5 s |
| `prepare` | derives three input files from the records | `data.h5`, internet | 10 s |
| `data` | checks place and SHA-256 of the input files | – | 5 s |
| `analysis` | runs both programs | input files | 5 min with 6 processes |
| `compare` | compares program 1 with program 2, and the new with the stored results | `analysis` | 1 s |
| `source` | writes the source data again and compares them | `analysis` | 15 s |
| `signals` | prepares the luminescence signals and their channel order | `analysis` | 30 s |
| `all` | `prepare`, `data`, `analysis`, `compare`, `source`, `tests` | | |

The network scripts in `analysis/network/` are started from the folder that `analysis` has made, after `signals`. The variable
`NETWORK_OUT` sets the output folder: `analysis/network/run1/` for the orders 1 to 4 and `analysis/network/extra1/` for order 5,
which reads the importance values of `run1`. `NETWORK_THREADS` sets the number of threads. It changes the rounding in the
training and thus the trained networks. The stored results come from one thread in order 2 and four threads in the others.

| Order | Scripts |
|:--:|:--|
| 1 | `p1_scores.py <0..2> <centred\|uncentred>`; `p1_attributions.py <r> <r>`, r = 0 to 9; `p2_target.py <t> <t>`, t = 1 to 5, 7 to 11, 13 to 17, 19 to 23; `p5_expected.py <0..3>` |
| 2 | `p4_coverage.py <r> <r> 20000`, r = 0 to 9; `p9_shapley.py <0..2>`; `p8_alarm.py` |
| 3 | `p3_checks.py 10`; `p6_scores_summary.py 3`; `p7_importance.py 10`; `p10_coverage_summary.py`; `p13_windows.py`; `p16_ridge.py` |
| 4 | `p11_sensitivity.py <0..2> <norepair\|unshifted>`; `p12_sensitivity_summary.py variants`; `p15_extra.py` |
| 5 | `p17_same_cells.py <0..2>`; `p18_ref.py`; `p19_film_units.py`; `p20_coverage_extra.py share 0 0`; `p20_coverage_extra.py <norep\|retrain> <-1 1\|2 4\|5 8\|9 11>`; `p21_extra_summary.py` |

The second program in `analysis/network/second_program/` recalculates the results from the predictions and importance values:

| Order | Scripts |
|:--:|:--|
| 1 | `a1_channel_order.py`; `a2_scores.py analysis/network/run1`; `a3_checks.py analysis/network/run1`; `a6_equivalence.py` |
| 2 | `a4_coverage.py sim <seed> <populations>`; `a4_coverage.py analysis/network/run1 none <refits> <draws> <jackknife draws>`; `a5_summary.py none`; `<refits>` is a list such as `0,1,2` |
| 3 | `b_n1.py analysis/network/extra1`; `b_n2.py`; `b_n3.py`; `b_expected.py`; `b_coverage.py <k> <seed> <draws> <jackknife draws>`, k = 4, 8, 16, 32, 100, each with the seeds 11 and 12; `b_summary.py`; `b_comparison.py` |

`p14_compare_runs.py` compares `run1` with `run2`. Trained weights and importance values of single cells are not included
because of their size; the predictions for all test cells and all summaries are.

## Checks

* **Two programs.** Both follow `analysis/SPEC.md`. They share 3,329 values in the main items (3,076 calculated, 253
  simulated) and 2,867 in the items R1 to R11. Calculated values agree within the limits in `tools/agreement.py` and
  simulated values within three combined standard errors, with the exceptions below. The agreement checks the code and
  is not an independent replication of the experiments.
* **Exceptions.** Two simulated values differ by more than three combined standard errors and agree after a repeat with
  more draws (`R10_repeat.csv`, `extra/p2_part/`). Ten changes of variance components in models with the film thickness
  exceed the relative limit of 1e-5, with a largest difference of 2.6e-5.
* **Repeatability.** `run1` and `run2`, and `extra1` and `extra2`, were calculated with the same seeds.
* **Files.** `SHA256SUMS` holds the checksums of the code, the results and the texts.

## License

Code: [MIT](LICENSE). Stored results: [CC BY 4.0](LICENSE-DATA), except those of laboratory B. These are
derived from a source under CC BY-NC 4.0, and the terms of that source apply. The source records keep their own licenses.
