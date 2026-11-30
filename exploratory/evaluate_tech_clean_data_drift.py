# Databricks notebook source
# MAGIC %md
# MAGIC # TECH Clean CA Data Drift & ASHP Model Evaluation
# MAGIC
# MAGIC ### Goal
# MAGIC We pulled a new batch of TECH Clean CA data (TECH last updated 10/20/2026). The previous pull was 3/19/2024.
# MAGIC This notebook asks:
# MAGIC 1. **Data drift**: how do projects starting on/after 2024-03-19 ("new") differ from projects starting before
# MAGIC    2024-03-19 ("old")?
# MAGIC 2. **Model performance on new data**: on one shared test set of new TECH Clean projects, how do these
# MAGIC    models compare?
# MAGIC    - `ashp_model_v1.5.1`: the production model, trained on the previous pull.
# MAGIC    - **v1.6.0 all data**: retrained here on all data, including the new batch.
# MAGIC    - **v1.6.0 recent data**: retrained here on TECH Clean projects from 2023 onward plus MassSave projects
# MAGIC      from 2017 onward.
# MAGIC
# MAGIC   We train the v1.6.0 candidates here instead of using their logged MLflow runs, so we control the split
# MAGIC   and no test project is in any model's training data. Logged MLflow metrics are not used.
# MAGIC
# MAGIC ### Metrics
# MAGIC We use the same definitions as `src/modeling_util.ModelHelper`:
# MAGIC - **MAE**: *median* absolute error (`sklearn.metrics.median_absolute_error`).
# MAGIC - **MDAPE**: median absolute percentage error.
# MAGIC - **RMSE**: root mean squared error.
# MAGIC
# MAGIC We also report the median signed error (actual - predicted; positive means the model under-predicts) and how
# MAGIC often the actual cost falls inside the predicted 20th-80th percentile band (60% for a calibrated model).
# MAGIC
# MAGIC ### Inputs
# MAGIC - `processed.upfront_costs.ashp_training_features` (this branch, via `MODE`)
# MAGIC - `processed.upfront_costs.techcleanca` (this branch, via `MODE`): used for exact project start dates
# MAGIC - `processed.upfront_costs.ashp_training_features` (production): used for the PPI basis of v1.5.1
# MAGIC - MLflow experiment `/Shared/upfront_cost_ashp_model`: run `ashp_model_v1.5.1`

# COMMAND ----------

# MAGIC %md ### Set Up

# COMMAND ----------

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import pyspark.sql.functions as F
import seaborn as sns
from mlflow.tracking import MlflowClient
from scipy import stats
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import make_scorer, mean_squared_error, median_absolute_error
from sklearn.model_selection import RandomizedSearchCV
from skpro.regression.multiquantile import MultipleQuantileRegressor

from dmlutils import sparkdb

from src.modeling_util import ModelHelper

# COMMAND ----------

dbutils.widgets.dropdown(
    "mode", "feature", ["feature", "main"]
)  # mode to read delta tables in (see `sparkdb.modify_db_table_name()`)
MODE = dbutils.widgets.get("mode")

# COMMAND ----------

# MAGIC %md #### Constants

# COMMAND ----------

# Projects starting on/after this date are "new" (this was the date of the previous TECH Clean pull)
CUTOFF_DATE = pd.Timestamp("2024-03-19")

# The "recent data" candidate trains on TECH Clean projects since 2023 plus MassSave projects since 2017 (MassSave
# is all pre-2023, but is kept for geographic diversity and to hedge against TECH Clean-specific biases). The filter
# is on the `year` column of the training features table.
RECENT_TECH_CLEAN_START_YEAR = 2023
RECENT_MASS_SAVE_START_YEAR = 2017

EXPERIMENT_NAME = "/Shared/upfront_cost_ashp_model"
V151_RUN_NAME = "ashp_model_v1.5.1"

# Model labels used in tables and charts
V151 = "v1.5.1 (production)"
V160_ALL = "v1.6.0 all data"
V160_RECENT = "v1.6.0 recent data"

# PPI basis that v1.5.1's training targets were adjusted to. `None` means read it from the production
# training features table (see Section 3b). Set it here to override.
V151_PPI_BASIS_OVERRIDE = None

# Training setup, mirrored from `src/2_train/train_ashp_quantile_regressor.py` and `ModelHelper`
TARGET = "project_cost_adjusted"
BOOLEAN_FEATURES = ["ducted", "had_duct_replacement", "had_panel_upgrade"]
NUMERIC_FEATURES = ["heating_capacity_tons", "sqft", "seer", "hspf_region_iv"]
FEATURES = [
    "heating_capacity_tons",
    "sqft",
    "seer",
    "hspf_region_iv",
    "had_duct_replacement",
    "had_panel_upgrade",
    "ducted",
]  # same order as the training script
QUANTILES = [0.20, 0.5, 0.80]
L1_ALPHAS = [0.001, 0.01, 0.1, 1, 5]  # hyperparameter grid for `QuantileRegressor(alpha=...)`
CV_FOLDS = 5

# Share of new TECH Clean projects held out as the shared test set
TEST_FRACTION = 0.2
RANDOM_STATE = 42

# Minimum number of projects for a quarter to be shown in binned charts
MIN_BIN_COUNT = 20

# Data groups
MASS = "MassSave (all old)"
TECH_OLD = "TECH Clean, started < 2024-03-19"
TECH_NEW = "TECH Clean, started >= 2024-03-19"
GROUP_ORDER = [TECH_OLD, TECH_NEW]  # groups compared in the data drift section

# Fixed categorical colors: color follows the entity across every chart
GROUP_COLORS = {TECH_OLD: "#257de0", TECH_NEW: "#f47230"}
MODEL_COLORS = {V151: "#257de0", V160_ALL: "#f47230", V160_RECENT: "#00b894"}

sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#cccccc", "grid.color": "#ebebeb"})

# COMMAND ----------

# MAGIC %md #### Helper functions

# COMMAND ----------


def convert_like_training(pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the same dtype conversions as the ASHP training script.

    Booleans become 1 / 0 / NaN, and `project_cost_adjusted` and `sqft` become numeric.
    The other numeric features are also converted so we can plot them; this has no effect on values
    that are already numeric, which is the case in training.

    Parameters
    ----------
    pdf : pandas.DataFrame
        Rows from the ASHP training features table.

    Returns
    -------
    pandas.DataFrame
        A converted copy of `pdf`.
    """
    pdf = pdf.copy()
    for column in [TARGET, "project_cost_raw"] + NUMERIC_FEATURES:
        pdf[column] = pd.to_numeric(pdf[column])
    for column in BOOLEAN_FEATURES:
        pdf[column] = np.where(
            pdf[column] == True,  # noqa: E712
            1,
            np.where(pdf[column] == False, 0, np.nan),  # noqa: E712
        )
    return pdf


def filter_like_training(pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the training script's outlier filters on square footage and project cost.

    Parameters
    ----------
    pdf : pandas.DataFrame
        Converted rows (see `convert_like_training`).

    Returns
    -------
    pandas.DataFrame
        Rows within the training ranges.
    """
    return pdf[(pdf["sqft"] > 100) & (pdf["sqft"] <= 6000) & (pdf[TARGET] <= 60000) & (pdf[TARGET] > 0)]


def model_ready(pdf: pd.DataFrame, features: list) -> pd.DataFrame:
    """
    Reproduce the full training preprocessing: convert, filter outliers, then drop rows missing a feature or target.

    Row index is preserved, so rows can be traced back to `ashp_raw_pd`.

    Parameters
    ----------
    pdf : pandas.DataFrame
        Raw rows from the ASHP training features table.
    features : list
        Model features.

    Returns
    -------
    pandas.DataFrame
        Rows ready to score.
    """
    return filter_like_training(convert_like_training(pdf)).dropna(subset=features + [TARGET])


def filter_recent_training_data(pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to the training data for the "recent data" candidate.

    Parameters
    ----------
    pdf : pandas.DataFrame
        Raw rows from the ASHP training features table.

    Returns
    -------
    pandas.DataFrame
        TECH Clean rows from `RECENT_TECH_CLEAN_START_YEAR` onward and MassSave (all other programs) rows from
        `RECENT_MASS_SAVE_START_YEAR` onward, in their original order.
    """
    year = pd.to_numeric(pdf["year"])
    is_tech = pdf["program"] == "techclean_ca"
    keep = (is_tech & (year >= RECENT_TECH_CLEAN_START_YEAR)) | (~is_tech & (year >= RECENT_MASS_SAVE_START_YEAR))
    return pdf[keep]


def compute_metrics(y_true, y_pred, lower=None, upper=None) -> dict:
    """
    Compute the standard evaluation metrics, using the same definitions as `ModelHelper.log_model`.

    Parameters
    ----------
    y_true : array-like
        Actual project costs.
    y_pred : array-like
        Predicted (median) project costs.
    lower : array-like, optional
        Predicted 20th percentile, used for interval coverage.
    upper : array-like, optional
        Predicted 80th percentile, used for interval coverage.

    Returns
    -------
    dict
        n, MAE (median absolute error), MDAPE, RMSE, median signed error and, if provided, 20-80 coverage.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    metrics = {
        "n": len(y_true),
        "MAE": median_absolute_error(y_true, y_pred),
        "MDAPE": ModelHelper.median_absolute_percentage_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "median_signed_error": np.median(y_true - y_pred),
    }
    if lower is not None and upper is not None:
        metrics["coverage_20_80"] = np.mean((y_true >= np.asarray(lower)) & (y_true <= np.asarray(upper)))
    return metrics


def bootstrap_mae_ci(y_true, y_pred, n_boot=1000, seed=42) -> tuple:
    """
    Compute a bootstrap 95% confidence interval for the median absolute error.

    Parameters
    ----------
    y_true : array-like
        Actual project costs.
    y_pred : array-like
        Predicted project costs.
    n_boot : int
        Number of bootstrap resamples.
    seed : int
        Random seed.

    Returns
    -------
    tuple
        (lower, upper) bounds of the 95% interval.
    """
    abs_errors = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float).ravel())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(abs_errors), size=(n_boot, len(abs_errors)))
    boot = np.median(abs_errors[idx], axis=1)
    return tuple(np.percentile(boot, [2.5, 97.5]))


def population_stability_index(reference, current, n_bins=10) -> float:
    """
    Compute the population stability index (PSI) of `current` relative to `reference`.

    Bins are deciles of the reference distribution. Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift,
    > 0.25 large shift.

    Parameters
    ----------
    reference : array-like
        Reference (old) values.
    current : array-like
        Current (new) values.
    n_bins : int
        Number of quantile bins.

    Returns
    -------
    float
        The PSI, or NaN if there are too few distinct values to bin.
    """
    reference = pd.Series(reference).dropna().to_numpy()
    current = pd.Series(current).dropna().to_numpy()
    if len(reference) == 0 or len(current) == 0:
        return np.nan
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return np.nan
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-6, None)
    cur_pct = np.clip(np.histogram(current, edges)[0] / len(current), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


# COMMAND ----------

# MLflow helpers
client = MlflowClient()
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)


def get_run(run_name: str):
    """
    Get the most recent MLflow run with a given run name in the ASHP experiment.

    Parameters
    ----------
    run_name : str
        MLflow run name.

    Returns
    -------
    mlflow.entities.Run
        The matching run.
    """
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["attributes.start_time DESC"],
    )
    if len(runs) == 0:
        raise ValueError(f"No run named {run_name} in {EXPERIMENT_NAME}")
    if len(runs) > 1:
        print(f"WARNING: {len(runs)} runs named {run_name}; using the most recent ({runs[0].info.run_id})")
    return runs[0]


def train_quantile_model(train_pd: pd.DataFrame) -> RandomizedSearchCV:
    """
    Train an ASHP quantile regressor the same way as `src/2_train/train_ashp_quantile_regressor.py`.

    Rows are shuffled first, as `train_test_split` does in production, so the cross-validation folds mix programs
    and years. Every value in `L1_ALPHAS` is tried, and the best is refit on all of `train_pd`.

    Parameters
    ----------
    train_pd : pandas.DataFrame
        Model-ready training rows (see `model_ready`).

    Returns
    -------
    sklearn.model_selection.RandomizedSearchCV
        The fitted search; `best_estimator_` is the trained model.
    """
    shuffled = train_pd.sample(frac=1, random_state=RANDOM_STATE)
    model = MultipleQuantileRegressor(
        quantile_regressor=QuantileRegressor(solver="highs", alpha=1),
        alpha_name="quantile",
        alpha=QUANTILES,
        n_jobs=3,
        sort_quantiles=True,
    )
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions={"quantile_regressor": [QuantileRegressor(solver="highs", alpha=a) for a in L1_ALPHAS]},
        cv=CV_FOLDS,
        scoring=make_scorer(median_absolute_error, greater_is_better=False),
        n_iter=len(L1_ALPHAS),
        random_state=RANDOM_STATE,
    )
    search.fit(shuffled[FEATURES], shuffled[TARGET])
    return search


def predict(model_entry: dict, pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Predict median, 20th, and 80th percentile costs for model-ready rows.

    Parameters
    ----------
    model_entry : dict
        Keys: `model` (fitted `MultipleQuantileRegressor`), `features` (column order the model expects), and
        `scale` (multiplier applied to predictions, e.g. to move them to a different PPI dollar basis).
    pdf : pandas.DataFrame
        Model-ready rows (see `model_ready`).

    Returns
    -------
    pandas.DataFrame
        Columns `predicted`, `lower`, `upper`, indexed like `pdf`.
    """
    X = pdf[model_entry["features"]]
    scale = model_entry["scale"]
    median = np.asarray(model_entry["model"].predict(X), dtype=float).ravel()
    quantiles = model_entry["model"].predict_quantiles(X, alpha=[0.2, 0.8])
    return pd.DataFrame(
        {
            "predicted": median * scale,
            "lower": quantiles.iloc[:, 0].to_numpy() * scale,
            "upper": quantiles.iloc[:, 1].to_numpy() * scale,
        },
        index=pdf.index,
    )


# COMMAND ----------

# MAGIC %md ### Load Data

# COMMAND ----------

# ASHP training features (TECH Clean + MassSave), exactly as the training script reads them
ashp_features_table = sparkdb.modify_db_table_name("processed.upfront_costs.ashp_training_features", MODE)
ashp_raw_pd = spark.table(ashp_features_table).toPandas()

# Exact project start/end dates come from the processed TECH Clean table, since the features table keeps only
# year and month
techclean_table = sparkdb.modify_db_table_name("processed.upfront_costs.techcleanca", MODE)
tech_dates = (
    spark.table(techclean_table).select("id", "start_date", "end_date").toPandas().drop_duplicates("id").set_index("id")
)

# COMMAND ----------


def add_period(pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Add each project's start date and its old/new data group.

    The start date falls back to the end date when the start date is missing (as in `process_tech_clean_ca`).
    Non-TECH Clean (MassSave) projects all pre-date 2022, so they are all "old".

    Parameters
    ----------
    pdf : pandas.DataFrame
        Rows from a training features table with `id` and `program` columns.

    Returns
    -------
    pandas.DataFrame
        `pdf` with `start_date`, `date_source`, and `group` columns added.
    """
    pdf = pdf.copy()
    start = pd.to_datetime(pdf["id"].map(tech_dates["start_date"]))
    end = pd.to_datetime(pdf["id"].map(tech_dates["end_date"]))
    pdf["start_date"] = start.fillna(end)
    pdf["date_source"] = np.select([start.notna(), end.notna()], ["start_date", "end_date"], default="missing")
    is_tech = pdf["program"] == "techclean_ca"
    pdf["group"] = np.select(
        [~is_tech, pdf["start_date"] >= CUTOFF_DATE, pdf["start_date"] < CUTOFF_DATE],
        [MASS, TECH_NEW, TECH_OLD],
        default="TECH Clean, no date",
    )
    return pdf


ashp_raw_pd = add_period(ashp_raw_pd)

# COMMAND ----------

# How many projects are in each group, and how was the start date determined?
display(
    ashp_raw_pd.groupby(["program", "group", "date_source"])
    .size()
    .rename("n_projects")
    .reset_index()
    .sort_values(["program", "group"])
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Data Drift: New vs. Old Projects
# MAGIC
# MAGIC We compare TECH Clean projects that started before 2024-03-19 ("old") with those that started on/after it
# MAGIC ("new"). MassSave projects are all old and come from a different program in a different market, so they are
# MAGIC left out of this section.
# MAGIC
# MAGIC Distributions use rows inside the training script's square footage and cost ranges, including rows with
# MAGIC missing features.

# COMMAND ----------

# Converted, in-range TECH Clean rows (no `dropna`), used for distribution comparisons
drift_pd = filter_like_training(convert_like_training(ashp_raw_pd))
drift_pd = drift_pd[drift_pd["group"].isin(GROUP_ORDER)]

# Row counts at each stage of the training preprocessing, by group
stage_counts = pd.DataFrame(
    {
        "all rows": ashp_raw_pd["group"].value_counts(),
        "in sqft & cost range": drift_pd["group"].value_counts(),
        "model-ready (no missing features)": model_ready(ashp_raw_pd, FEATURES)["group"].value_counts(),
    }
).reindex(GROUP_ORDER)
display(stage_counts.reset_index(names="group"))

# COMMAND ----------

# MAGIC %md ### 1a. Volume and cost over time (TECH Clean)

# COMMAND ----------

tech_quarterly = (
    ashp_raw_pd[ashp_raw_pd["program"] == "techclean_ca"]
    .assign(
        quarter=lambda df: df["start_date"].dt.to_period("Q").dt.to_timestamp(),
        cost=lambda df: pd.to_numeric(df[TARGET]),
    )
    .groupby("quarter")
    .agg(
        n_projects=("id", "size"),
        median_cost=("cost", "median"),
        p25_cost=("cost", lambda s: s.quantile(0.25)),
        p75_cost=("cost", lambda s: s.quantile(0.75)),
    )
    .reset_index()
)

fig, (ax_n, ax_cost) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
ax_n.bar(tech_quarterly["quarter"], tech_quarterly["n_projects"], width=70, color=GROUP_COLORS[TECH_OLD])
ax_n.set(ylabel="Projects started", title="TECH Clean projects per quarter")
ax_cost.fill_between(
    tech_quarterly["quarter"],
    tech_quarterly["p25_cost"],
    tech_quarterly["p75_cost"],
    color=GROUP_COLORS[TECH_OLD],
    alpha=0.15,
    lw=0,
    label="25th-75th percentile",
)
ax_cost.plot(
    tech_quarterly["quarter"], tech_quarterly["median_cost"], color=GROUP_COLORS[TECH_OLD], lw=2, label="Median"
)
ax_cost.set(ylabel="Adjusted project cost ($)", title="TECH Clean adjusted project cost by start quarter")
for ax in (ax_n, ax_cost):
    ax.axvline(CUTOFF_DATE, color="#555555", ls="--", lw=1)
ax_n.text(CUTOFF_DATE, ax_n.get_ylim()[1] * 0.95, "  previous pull (2024-03-19)", va="top", fontsize=9, color="#555555")
ax_cost.legend(loc="upper left", frameon=False)
ax_cost.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md ### 1b. Summary statistics by group

# COMMAND ----------

summary_cols = ["project_cost_raw", TARGET] + NUMERIC_FEATURES
summary = (
    drift_pd.groupby("group")[summary_cols]
    .describe(percentiles=[0.25, 0.5, 0.75])
    .stack(level=0)[["count", "mean", "25%", "50%", "75%"]]
    .unstack(level=0)
    .swaplevel(axis=1)
    .reindex(columns=GROUP_ORDER, level=0)
)
display(summary.round(2).reset_index(names="variable"))

# COMMAND ----------


# MAGIC %md ### 1c. Distributions of the target and features

# COMMAND ----------

dist_cols = ["project_cost_raw", TARGET] + NUMERIC_FEATURES
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, column in zip(axes.ravel(), dist_cols):
    sns.histplot(
        data=drift_pd,
        x=column,
        hue="group",
        hue_order=GROUP_ORDER,
        palette=GROUP_COLORS,
        stat="percent",
        common_norm=False,
        element="step",
        fill=False,
        bins=40,
        linewidth=1.5,
        ax=ax,
    )
    ax.set(title=column, xlabel="", ylabel="% of group")
    if ax is not axes.ravel()[0]:
        ax.get_legend().remove()
sns.move_legend(axes.ravel()[0], "upper right", title=None, frameon=False, fontsize=8)
plt.suptitle("Distributions by group (each group normalized to 100%)")
plt.tight_layout()
plt.show()

# COMMAND ----------

binary_rates = (
    drift_pd.groupby("group")[BOOLEAN_FEATURES]
    .mean()  # NaN-aware: share of non-missing rows that are 1
    .mul(100)
    .reindex(GROUP_ORDER)
    .T.reset_index(names="feature")
    .melt(id_vars="feature", var_name="group", value_name="pct_true")
)
fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(
    data=binary_rates,
    x="feature",
    y="pct_true",
    hue="group",
    hue_order=GROUP_ORDER,
    palette=GROUP_COLORS,
    errorbar=None,
    saturation=1,
    ax=ax,
    edgecolor="white",
    linewidth=2,
)
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f%%", fontsize=8, padding=2)
ax.set(xlabel="", ylabel="% of non-missing rows = True", title="Binary feature rates by group")
ax.legend(title=None, frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1d. Drift statistics
# MAGIC
# MAGIC For each variable, we compare new TECH Clean projects against old TECH Clean projects. KS = two-sample
# MAGIC Kolmogorov-Smirnov statistic (0 = identical distributions, 1 = no overlap). PSI < 0.1 is stable, 0.1-0.25
# MAGIC is a moderate shift, > 0.25 is a large shift. With thousands of rows, KS p-values are nearly always tiny, so
# MAGIC focus on the size of the shift (KS statistic, PSI, median shift) rather than significance.

# COMMAND ----------

old_rows = drift_pd[drift_pd["group"] == TECH_OLD]
new_rows = drift_pd[drift_pd["group"] == TECH_NEW]
drift_rows = []
for column in dist_cols + BOOLEAN_FEATURES:
    old_values, new_values = old_rows[column].dropna(), new_rows[column].dropna()
    ks = stats.ks_2samp(old_values, new_values)
    drift_rows.append(
        {
            "variable": column,
            "old_median": old_values.median(),
            "new_median": new_values.median(),
            "old_mean": old_values.mean(),
            "new_mean": new_values.mean(),
            "pct_change_mean": (new_values.mean() / old_values.mean() - 1) * 100,
            "ks_stat": ks.statistic,
            "ks_pvalue": ks.pvalue,
            "psi": population_stability_index(old_values, new_values),
        }
    )
drift_stats = pd.DataFrame(drift_rows)
display(drift_stats.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Train/Test Split
# MAGIC
# MAGIC Every model is scored on the same test set: a random `TEST_FRACTION` of the model-ready new TECH Clean
# MAGIC projects. v1.5.1 was trained on the 2024-03-19 pull, and both v1.6.0 candidates are trained below with the
# MAGIC test set removed, so no model has seen any test project.
# MAGIC
# MAGIC Training sets (both exclude the test set):
# MAGIC - **v1.6.0 all data**: every other model-ready row (all MassSave, all TECH Clean).
# MAGIC - **v1.6.0 recent data**: TECH Clean projects from 2023 onward plus MassSave projects from 2017 onward.
# MAGIC
# MAGIC Validation: as in the production training script, hyperparameters are chosen by `CV_FOLDS`-fold
# MAGIC cross-validation within each training set.

# COMMAND ----------

model_pd = model_ready(ashp_raw_pd, FEATURES)
new_pd = model_pd[model_pd["group"] == TECH_NEW]
test_pd = new_pd.sample(frac=TEST_FRACTION, random_state=RANDOM_STATE)
not_test_pd = model_pd.drop(index=test_pd.index)

train_sets = {
    V160_ALL: not_test_pd,
    V160_RECENT: filter_recent_training_data(not_test_pd),
}

split_counts = (
    pd.DataFrame(
        {
            **{f"train: {name}": pdf["group"].value_counts() for name, pdf in train_sets.items()},
            "test": test_pd["group"].value_counts(),
        }
    )
    .fillna(0)
    .astype(int)
)
split_counts.loc["total"] = split_counts.sum()
display(split_counts.reset_index(names="group"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Models
# MAGIC
# MAGIC ### 3a. Train the v1.6.0 candidates
# MAGIC
# MAGIC Same model, hyperparameter grid, and scorer as `src/2_train/train_ashp_quantile_regressor.py`. These models
# MAGIC are not logged to MLflow.

# COMMAND ----------

searches = {}
for name, train_pd in train_sets.items():
    print(f"Training {name} on {len(train_pd)} rows")
    searches[name] = train_quantile_model(train_pd)

# Cross-validation results: mean_cv_mae is the CV median absolute error
for name, search in searches.items():
    print(f"{name}: best {search.best_params_['quantile_regressor']}")
    display(
        pd.DataFrame(
            {
                "quantile_regressor": [str(p["quantile_regressor"]) for p in search.cv_results_["params"]],
                "mean_cv_mae": -search.cv_results_["mean_test_score"],
                "std_cv_mae": search.cv_results_["std_test_score"],
            }
        ).round(1)
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3b. Load the production model (v1.5.1)
# MAGIC
# MAGIC **Dollar basis.** `project_cost_adjusted` scales each project to the *latest* producer price index (PPI)
# MAGIC available when the features table was built. v1.5.1 learned costs in its own (older) PPI dollars, while this
# MAGIC branch's targets are in newer PPI dollars, so inflation alone would make v1.5.1 look like it under-predicts.
# MAGIC We rescale v1.5.1's predictions to this branch's PPI basis, which matches how v1.5.1 would perform after
# MAGIC re-running the pipeline without retraining.

# COMMAND ----------

v151_run = get_run(V151_RUN_NAME)
v151_model = mlflow.sklearn.load_model(f"runs:/{v151_run.info.run_id}/model")
v151_features = mlflow.artifacts.load_dict(f"runs:/{v151_run.info.run_id}/features.json")["features"]
assert set(v151_features) == set(FEATURES), f"v1.5.1 uses different features: {v151_features}"
print(f"v1.5.1 run {v151_run.info.run_id}; features: {v151_features}")

# COMMAND ----------

# PPI basis of this branch's targets
new_ppi_basis = pd.to_numeric(ashp_raw_pd["most_recent_ppi"]).dropna().unique()
assert len(new_ppi_basis) == 1, f"Expected one PPI basis, found {new_ppi_basis}"
new_ppi_basis = float(new_ppi_basis[0])

# PPI basis of v1.5.1's targets: read from the production training features table (not modified by MODE)
PROD_ASHP_FEATURES_TABLE = "processed.upfront_costs.ashp_training_features"
if V151_PPI_BASIS_OVERRIDE is not None:
    v151_ppi_basis = float(V151_PPI_BASIS_OVERRIDE)
    print(f"Using overridden v1.5.1 PPI basis: {v151_ppi_basis}")
else:
    prod_props = spark.sql(f"SHOW TBLPROPERTIES {PROD_ASHP_FEATURES_TABLE}").toPandas()
    prod_release = prod_props.loc[prod_props["key"] == "release_version", "value"].tolist()
    print(f"Production features table release_version: {prod_release or 'not set'}")
    if prod_release and prod_release[0].lstrip("v") != "1.5.1":
        print("WARNING: production features table is not tagged v1.5.1. Consider setting V151_PPI_BASIS_OVERRIDE.")
    v151_ppi_basis = float(spark.table(PROD_ASHP_FEATURES_TABLE).agg(F.max("most_recent_ppi")).first()[0])

ppi_scale = new_ppi_basis / v151_ppi_basis
print(f"PPI basis: v1.5.1 = {v151_ppi_basis:.3f}, this branch = {new_ppi_basis:.3f}, scale = {ppi_scale:.4f}")

# COMMAND ----------

# Every model to compare, with the features it expects and the scale applied to its predictions
models = {
    V151: {"model": v151_model, "features": v151_features, "scale": ppi_scale},
    **{
        name: {"model": search.best_estimator_, "features": FEATURES, "scale": 1.0} for name, search in searches.items()
    },
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Comparison on the Test Set (New TECH Clean Projects)

# COMMAND ----------

predictions = {name: predict(entry, test_pd) for name, entry in models.items()}
y_test = test_pd[TARGET]

comparison_rows = []
for name, preds in predictions.items():
    ci_low, ci_high = bootstrap_mae_ci(y_test, preds["predicted"])
    comparison_rows.append(
        {
            "model": name,
            **compute_metrics(y_test, preds["predicted"], preds["lower"], preds["upper"]),
            "MAE_95ci_low": ci_low,
            "MAE_95ci_high": ci_high,
        }
    )
comparison = pd.DataFrame(comparison_rows).set_index("model")
display(comparison.round(3).reset_index())

# COMMAND ----------

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric in zip(axes, ["MAE", "MDAPE", "RMSE"]):
    positions = np.arange(len(comparison))
    colors = [MODEL_COLORS[name] for name in comparison.index]
    ax.bar(positions, comparison[metric], color=colors, edgecolor="white", linewidth=2)
    if metric == "MAE":
        # Bootstrap 95% CI whiskers
        ax.vlines(positions, comparison["MAE_95ci_low"], comparison["MAE_95ci_high"], color="#333333", lw=1)
    ax.set_xticks(positions, comparison.index, rotation=15)
    ax.set(xlabel="", title=metric + (" (95% bootstrap CI)" if metric == "MAE" else ""))
plt.suptitle(f"Test set: {len(test_pd)} new TECH Clean projects (lower is better)")
plt.tight_layout()
plt.show()

# COMMAND ----------

fig, axes = plt.subplots(1, len(predictions), figsize=(5 * len(predictions), 4.5), sharex=True, sharey=True)
lim = [0, max(y_test.max(), max(p["predicted"].max() for p in predictions.values()))]
for ax, (name, preds) in zip(axes, predictions.items()):
    ax.scatter(y_test, preds["predicted"], s=10, alpha=0.3, lw=0, color=MODEL_COLORS[name])
    ax.plot(lim, lim, color="#888888", lw=1, ls="--", label="predicted = actual")
    ax.set(xlabel="Actual adjusted cost ($)", title=name)
axes[0].set_ylabel("Predicted median cost ($)")
axes[0].legend(frameon=False, loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()

# COMMAND ----------

# Does any model drift over the new period? Median residual by project start quarter.
quarter = test_pd["start_date"].dt.to_period("Q").dt.to_timestamp()
quarter_counts = quarter.value_counts()
fig, ax = plt.subplots(figsize=(10, 4.5))
for name, preds in predictions.items():
    residual_q = (y_test - preds["predicted"]).groupby(quarter).median()
    residual_q = residual_q[quarter_counts.reindex(residual_q.index) >= MIN_BIN_COUNT]
    ax.plot(residual_q.index, residual_q.values, marker="o", ms=5, lw=2, color=MODEL_COLORS[name], label=name)
ax.axhline(0, color="#888888", lw=1)
ax.set(
    xlabel="Project start quarter",
    ylabel="Median actual - predicted ($)",
    title=f"Test-set residuals by start quarter (quarters with >= {MIN_BIN_COUNT} test projects)",
)
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()
