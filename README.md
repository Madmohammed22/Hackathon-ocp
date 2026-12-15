# Cs prediction from the rock profile

Predicts the monthly acid consumption (Cs) of the three Axis 02 clients from pulp chemistry, and reports how far the prediction can be trusted.

## Setup

Python 3.9 or later.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put `dataset_Axe_01_.xlsx` and `dataset_Axe_02_.xlsx` in `~/Downloads`, or point to another folder:

```bash
export OCP_DATA_DIR=/path/to/folder
```

The Excel files are only read, never changed, and are not stored in this repository.

## Use

```bash
.venv/bin/python -m cs_model report
.venv/bin/python -m cs_model predict --client Client01_Axe02 --profile examples/profile.json
```

`report` takes about a minute or two and writes `outputs/report.md`, `outputs/model_card.md`, `outputs/cleaning_log.csv` and three charts.

`predict` takes one **monthly** profile. Copy `examples/profile.json` and change the values. The Element 4 / Element 1 ratio is computed if you leave it out. Read the warnings: they tell you when the profile is unlike the training data.

## Tests

```bash
.venv/bin/pytest
```

Tests that need the Excel files are skipped if the files are missing.

## Read before using the results

- Chemistry improves on the client average only from April 2025, after client 1's Cs jumped. Before that, the model equals the average. Part of the gain may be the model following that jump.
- The last known Cs is a better forecast.
- Ranking pulps is not validated: with only the date and no chemistry, the same model does almost as well. Use it to choose questions and plant trials, not to choose between pulps.
- 2026 Cs values are excluded because they look like targets.

## Questions for OCP

1. Are the 2026 Cs values measured or targets? Why are they identical for Axis 01 clients 2 to 6?
2. What are the elements, starting with Element 11?
3. Can we get daily or weekly Cs, tonnage per train and real consumption dates?
4. What changed at client 1 in February 2025, when Cs rose from about 5.50 to 5.68?
5. Can we get plant conditions: yield, excess sulfate, temperature, shutdowns?
6. Why did Axis 01 Elements 2 and 8 shift in April to June 2026?

Design: `docs/superpowers/specs/`. Plan: `docs/superpowers/plans/`.
