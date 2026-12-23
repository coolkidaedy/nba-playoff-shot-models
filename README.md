# Predicting NBA playoff shot selection

Estimate where an offense will take its shots in its next game against the same defense. Each forecast covers the restricted area, other paint, midrange, corner threes and above-the-break threes.

The analysis compares ordinary least squares, lasso, ridge, principal component regression and tree models. A second comparison tests whether the forecast improves when the predictors describe departures from the regular-season matchup. K-means supplies distances to shooting profiles. A venue-adjusted tensor decomposition learns how the timing of consecutive games relates to shot selection.

## Reproduce the analysis

Use Python 3.12 and GNU Make from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
make all
```

The first run downloads shot records from the [NBA Data Archive](https://huggingface.co/datasets/cdechoch/nba-data-archive) and schedules and box scores from [SportsDataverse](https://github.com/sportsdataverse/sportsdataverse-data/releases). For a repeat run with a complete local raw cache, use `make all FLAGS=--offline`. Tests work without downloads. Data and generated figures stay local.

| Command | Purpose |
| --- | --- |
| `make prepare` | Check shooting totals, construct profiles and pair consecutive verified games. |
| `make validate` | Build benchmarks and tune regression, tree and weighted forecasts using nested chronological splits. |
| `make evaluate` | Freeze benchmark settings and compute training and test errors. |
| `make figures` | Explore shot profiles with PCA, clustering and tensor decomposition. Recompute venue-adjusted variation and series bootstrap intervals. |
| `make pivot` | Fit the revised models, measure lasso selection frequency, run paired series bootstraps and generate comparison figures. |

## Results

Mean absolute error is measured in percentage points per region. Lower is better.

| Model | Validation | 2024 and 2025 playoffs |
| --- | ---: | ---: |
| Full ordinary least squares | 4.594 | 4.359 |
| Lasso | 4.439 | 4.276 |
| Pooled ridge with learned timing | 4.364 | 4.227 |

The five validation seasons cover 684 team forecasts. Every training window ends before its validation season. The 272 later forecasts are exploratory because the two seasons had already been examined in earlier work. Additional checks found similar performance with a fixed timing rule and separate regional regressions.

Look in `reports/shot_selection/pivot/` for `comparison.csv`, `intervals.csv`, `frequency.csv`, the model settings and the figures. Positive interval estimates favor the model over the reference. The settings file `plan.json` separates the initial model selection from follow-up comparisons.
