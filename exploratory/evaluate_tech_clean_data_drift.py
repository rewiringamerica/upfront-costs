# Databricks notebook source
# MAGIC %md
# MAGIC # TECH Clean CA Data Drift & ASHP Model Evaluation
# MAGIC
# MAGIC ### Goal
# MAGIC We pulled a new batch of TECH Clean CA data (TECH last updated 10/20/2026). The previous pull was 3/19/2024.
# MAGIC This notebook asks:
# MAGIC 1. **Data drift**: how do projects starting on/after 2024-03-19 ("new") differ from projects starting before
# MAGIC    2024-03-19 ("old")?
# MAGIC 2. **Current model on new data**: how does the production model `ashp_model_v1.5.1` perform on new TECH Clean
# MAGIC    projects (none of which it saw during training)?
# MAGIC 3. **`ashp_model_v1.6.0_all_data`**: logged metrics for the model trained on all data, including the new batch.
# MAGIC 4. **`ashp_model_v1.6.0_recent_data`**: logged metrics for the model trained on TECH Clean projects from 2023
# MAGIC    onward plus MassSave projects from 2017 onward.
# MAGIC 5. **Like-for-like comparison**: the logged metrics in (3) and (4) come from different random holdouts, so we
# MAGIC    rebuild each model's holdout and score every model on the *same* held-out new projects.
# MAGIC
# MAGIC ### Metrics
# MAGIC We use the same definitions `src/modeling_util.ModelHelper` uses for logged metrics, so the numbers here match
# MAGIC what is logged in MLflow:
# MAGIC - **MAE**: *median* absolute error (`sklearn.metrics.median_absolute_error`). This is what is logged as `val_mae`.
# MAGIC - **MDAPE**: median absolute percentage error.
# MAGIC - **RMSE**: root mean squared error.
# MAGIC
# MAGIC Where useful, we also report the median signed error (actual - predicted; positive means the model
# MAGIC under-predicts) and how often the actual cost falls inside the predicted 20th-80th percentile band
# MAGIC (60% for a calibrated model).
# MAGIC
# MAGIC ### Inputs
# MAGIC - `processed.upfront_costs.ashp_training_features` (this branch, via `MODE`)
# MAGIC - `processed.upfront_costs.techcleanca` (this branch, via `MODE`): used for exact project start dates
# MAGIC - `processed.upfront_costs.ashp_training_features` (production): used for the PPI basis of v1.5.1
# MAGIC - MLflow experiment `/Shared/upfront_cost_ashp_model`: runs `ashp_model_v1.5.1`, `ashp_model_v1.6.0_all_data`,
# MAGIC   `ashp_model_v1.6.0_recent_data`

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
from sklearn.metrics import mean_squared_error, median_absolute_error
from sklearn.model_selection import train_test_split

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

# `ashp_model_v1.6.0_recent_data` was trained on TECH Clean projects since 2023 plus MassSave projects since 2017
# (MassSave is all pre-2023, but is kept for geographic diversity and to hedge against TECH Clean-specific biases).
# We assume the filter is on the `year` column of the training features table. Section 5 checks that we rebuild its
# holdout exactly; if that check fails, update `filter_recent_training_data()` to match the filter used in training.
RECENT_TECH_CLEAN_START_YEAR = 2023
RECENT_MASS_SAVE_START_YEAR = 2017

EXPERIMENT_NAME = "/Shared/upfront_cost_ashp_model"
V151_RUN_NAME = "ashp_model_v1.5.1"
V160_ALL_RUN_NAME = "ashp_model_v1.6.0_all_data"
V160_RECENT_RUN_NAME = "ashp_model_v1.6.0_recent_data"

# PPI basis that v1.5.1's training targets were adjusted to. `None` means read it from the production
# training features table (see Section 2). Set it here to override.
V151_PPI_BASIS_OVERRIDE = None

# Training setup, mirrored from `src/2_train/train_ashp_quantile_regressor.py` and `ModelHelper`
TARGET = "project_cost_adjusted"
BOOLEAN_FEATURES = ["ducted", "had_duct_replacement", "had_panel_upgrade"]
NUMERIC_FEATURES = ["heating_capacity_tons", "sqft", "seer", "hspf_region_iv"]
TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42

# Data groups
MASS = "MassSave (all old)"
TECH_OLD = "TECH Clean, started < 2024-03-19"
TECH_NEW = "TECH Clean, started >= 2024-03-19"
GROUP_ORDER = [MASS, TECH_OLD, TECH_NEW]

# Fixed categorical colors: color follows the entity across every chart
GROUP_COLORS = {TECH_OLD: "#257de0", TECH_NEW: "#f47230", MASS: "#00b894"}
MODEL_COLORS = {V151_RUN_NAME: "#257de0", V160_ALL_RUN_NAME: "#f47230", V160_RECENT_RUN_NAME: "#00b894"}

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

    Row order and index are preserved, which lets us rebuild the exact train/test split.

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
    Reproduce the filter used to train `ashp_model_v1.6.0_recent_data`.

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


def load_logged_model(run_name: str) -> dict:
    """
    Load a logged ASHP model with its run, features, and logged test-set predictions.

    Parameters
    ----------
    run_name : str
        MLflow run name.

    Returns
    -------
    dict
        Keys: run_name, run, run_id, model, features, logged_predictions.
    """
    run = get_run(run_name)
    run_id = run.info.run_id
    return {
        "run_name": run_name,
        "run": run,
        "run_id": run_id,
        "model": mlflow.sklearn.load_model(f"runs:/{run_id}/model"),
        "features": mlflow.artifacts.load_dict(f"runs:/{run_id}/features.json")["features"],
        "logged_predictions": pd.read_csv(mlflow.artifacts.download_artifacts(f"runs:/{run_id}/predictions.csv")),
    }


def predict(model_info: dict, pdf: pd.DataFrame, scale: float = 1.0) -> pd.DataFrame:
    """
    Predict median, 20th, and 80th percentile costs for model-ready rows.

    Parameters
    ----------
    model_info : dict
        Output of `load_logged_model`.
    pdf : pandas.DataFrame
        Model-ready rows (see `model_ready`).
    scale : float
        Multiplier applied to predictions, e.g. to move them to a different PPI dollar basis.

    Returns
    -------
    pandas.DataFrame
        Columns `predicted`, `lower`, `upper`, indexed like `pdf`.
    """
    X = pdf[model_info["features"]]
    median = np.asarray(model_info["model"].predict(X), dtype=float).ravel()
    quantiles = model_info["model"].predict_quantiles(X, alpha=[0.2, 0.8])
    return pd.DataFrame(
        {
            "predicted": median * scale,
            "lower": quantiles.iloc[:, 0].to_numpy() * scale,
            "upper": quantiles.iloc[:, 1].to_numpy() * scale,
        },
        index=pdf.index,
    )


def logged_metrics_table(model_infos: list) -> pd.DataFrame:
    """
    Tabulate the validation metrics logged to MLflow for a list of models.

    Parameters
    ----------
    model_infos : list
        Outputs of `load_logged_model`.

    Returns
    -------
    pandas.DataFrame
        One row per model with MAE, MDAPE, RMSE (plus the other logged metrics).
    """
    rows = []
    for info in model_infos:
        logged = info["run"].data.metrics
        rows.append(
            {
                "model": info["run_name"],
                "n_test": len(info["logged_predictions"]),
                "MAE": logged.get("val_mae"),
                "MDAPE": logged.get("val_mdape"),
                "RMSE": logged.get("val_rmse"),
                "WMAPE": logged.get("val_wmape"),
                "MDAPE_variance": logged.get("val_mdape_variance"),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def show_logged_run(info: dict):
    """
    Display the logged metrics, best hyperparameters, search results, and a predicted-vs-actual plot for a run.

    Parameters
    ----------
    info : dict
        Output of `load_logged_model`.

    Returns
    -------
        None
    """
    print(
        f"Run: {info['run_name']} ({info['run_id']}), started {pd.to_datetime(info['run'].info.start_time, unit='ms')}"
    )
    print(f"Features: {info['features']}")
    display(logged_metrics_table([info]).round(2).reset_index())
    print("Best hyperparameters:")
    display(pd.DataFrame([info["run"].data.params]))
    search_path = mlflow.artifacts.download_artifacts(f"runs:/{info['run_id']}/randomized_search_results.csv")
    print("Randomized search results (mean_test_mae is the CV median absolute error):")
    display(pd.read_csv(search_path))

    preds = info["logged_predictions"]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(preds["actual"], preds["predicted"], s=10, alpha=0.3, color=MODEL_COLORS[info["run_name"]], lw=0)
    lim = [0, max(preds["actual"].max(), preds["predicted"].max())]
    ax.plot(lim, lim, color="#888888", lw=1, ls="--", label="predicted = actual")
    ax.set(xlabel="Actual adjusted cost ($)", ylabel="Predicted median cost ($)", title=f"{info['run_name']}: holdout")
    ax.legend(loc="upper left", frameon=False)
    plt.tight_layout()
    plt.show()


# COMMAND ----------

# MAGIC %md ### Load Data

# COMMAND ----------

# ASHP training features (TECH Clean + MassSave), exactly as the training script reads them.
# Row order matters: Section 5 rebuilds each model's train/test split from this frame.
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
# MAGIC "Old" data is everything that started before 2024-03-19: older TECH Clean projects plus all MassSave projects.
# MAGIC We split it into those two groups because MassSave is a different program in a different market, so mixing
# MAGIC it in would hide TECH Clean-specific drift. **The TECH Clean old vs. new comparison is the main one.**
# MAGIC
# MAGIC Distributions use rows inside the training script's square footage and cost ranges, but keep rows with missing
# MAGIC features, so we can see missingness separately.

# COMMAND ----------

# Converted, in-range rows (no `dropna`), used for distribution comparisons
drift_pd = filter_like_training(convert_like_training(ashp_raw_pd))
drift_pd = drift_pd[drift_pd["group"].isin(GROUP_ORDER)]
tech_drift_pd = drift_pd[drift_pd["group"].isin([TECH_OLD, TECH_NEW])]

# Row counts at each stage of the training preprocessing, by group
features_for_counts = NUMERIC_FEATURES + BOOLEAN_FEATURES
stage_counts = pd.DataFrame(
    {
        "all rows": ashp_raw_pd["group"].value_counts(),
        "in sqft & cost range": drift_pd["group"].value_counts(),
        "model-ready (no missing features)": model_ready(ashp_raw_pd, features_for_counts)["group"].value_counts(),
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

# MAGIC %md
# MAGIC ### 1c. Missingness and raw boolean encodings
# MAGIC
# MAGIC The new raw file renamed several source columns (e.g. `panel_upgrade` -> `electrical_service_upgrade`).
# MAGIC If a boolean column's raw encoding changed (say, to "Yes"/"No" strings), the training script's `== True` /
# MAGIC `== False` conversion turns every value into NaN and the rows get silently dropped. Check that here.

# COMMAND ----------

missingness = (
    convert_like_training(ashp_raw_pd[ashp_raw_pd["group"].isin(GROUP_ORDER)])
    .groupby("group")[NUMERIC_FEATURES + BOOLEAN_FEATURES]
    .agg(lambda s: s.isna().mean() * 100)
    .reindex(GROUP_ORDER)
    .T
)
print("% of rows missing (after conversion to numeric / 1-0-NaN):")
display(missingness.round(1).reset_index(names="feature"))

# COMMAND ----------

for column in BOOLEAN_FEATURES:
    raw_values = ashp_raw_pd[column].astype("object").where(ashp_raw_pd[column].notna(), "<null>").astype(str)
    print(f"Raw values of `{column}` (% of rows in each group):")
    display(
        pd.crosstab(raw_values, ashp_raw_pd["group"], normalize="columns")
        .reindex(columns=GROUP_ORDER)
        .mul(100)
        .round(1)
        .reset_index(names=column)
    )

# COMMAND ----------

# MAGIC %md ### 1d. Distributions of the target and features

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
# MAGIC ### 1e. Drift statistics
# MAGIC
# MAGIC For each variable, we compare new TECH Clean projects against (a) old TECH Clean projects and (b) all old
# MAGIC projects. KS = two-sample Kolmogorov-Smirnov statistic (0 = identical distributions, 1 = no overlap).
# MAGIC PSI < 0.1 is stable, 0.1-0.25 is a moderate shift, > 0.25 is a large shift. With thousands of rows, KS
# MAGIC p-values are nearly always tiny, so focus on the size of the shift (KS statistic, PSI, median shift)
# MAGIC rather than significance.

# COMMAND ----------

new_rows = drift_pd[drift_pd["group"] == TECH_NEW]
references = {
    "vs TECH old": drift_pd[drift_pd["group"] == TECH_OLD],
    "vs all old": drift_pd[drift_pd["group"].isin([TECH_OLD, MASS])],
}
drift_rows = []
for column in dist_cols + BOOLEAN_FEATURES:
    for reference_name, reference in references.items():
        ref_values, new_values = reference[column].dropna(), new_rows[column].dropna()
        ks = stats.ks_2samp(ref_values, new_values)
        drift_rows.append(
            {
                "variable": column,
                "comparison": reference_name,
                "old_median": ref_values.median(),
                "new_median": new_values.median(),
                "old_mean": ref_values.mean(),
                "new_mean": new_values.mean(),
                "pct_change_mean": (new_values.mean() / ref_values.mean() - 1) * 100,
                "ks_stat": ks.statistic,
                "ks_pvalue": ks.pvalue,
                "psi": population_stability_index(ref_values, new_values),
            }
        )
drift_stats = pd.DataFrame(drift_rows)
display(drift_stats.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1f. Relationship drift: has the cost-feature relationship changed?
# MAGIC
# MAGIC Feature distributions can be stable while the mapping from features to cost changes (concept drift), which
# MAGIC is what really hurts a regression model. Compare the median adjusted cost within bins of the two most
# MAGIC important size features.

# COMMAND ----------

MIN_BIN_COUNT = 20
binned = drift_pd.assign(
    tons_bin=lambda df: (df["heating_capacity_tons"] * 2).round() / 2,
    sqft_bin=lambda df: (df["sqft"] // 500) * 500 + 250,
)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, (bin_col, xlabel) in zip(axes, [("tons_bin", "Heating capacity (tons)"), ("sqft_bin", "Square footage")]):
    agg = binned.groupby(["group", bin_col])[TARGET].agg(["median", "size"]).reset_index()
    agg = agg[agg["size"] >= MIN_BIN_COUNT]
    for group in GROUP_ORDER:
        g = agg[agg["group"] == group]
        ax.plot(g[bin_col], g["median"], marker="o", markersize=5, lw=2, color=GROUP_COLORS[group], label=group)
    ax.set(xlabel=xlabel, ylabel="Median adjusted cost ($)")
axes[0].legend(frameon=False, fontsize=8)
plt.suptitle(f"Median adjusted cost by size (bins with >= {MIN_BIN_COUNT} projects)")
plt.tight_layout()
plt.show()

# COMMAND ----------

# Same comparison as a simple linear fit, to summarize how much each feature's marginal cost has moved.
# These are associations, not causal effects, and they ignore the quantile model's structure.
ols_rows = []
for group in [TECH_OLD, TECH_NEW]:
    g = model_ready(ashp_raw_pd[ashp_raw_pd["group"] == group], features_for_counts)
    X = np.column_stack([np.ones(len(g)), g[features_for_counts].to_numpy(dtype=float)])
    coefs, *_ = np.linalg.lstsq(X, g[TARGET].to_numpy(dtype=float), rcond=None)
    ols_rows.append(pd.Series(coefs, index=["intercept"] + features_for_counts, name=group))
display(pd.DataFrame(ols_rows).T.round(1).reset_index(names="term"))

# COMMAND ----------

# MAGIC %md ### 1g. Geographic mix (TECH Clean)

# COMMAND ----------

county_share = (
    pd.crosstab(tech_drift_pd["county_geoid"], tech_drift_pd["group"], normalize="columns")
    .mul(100)
    .reindex(columns=[TECH_OLD, TECH_NEW])
)
county_share["change_pct_points"] = county_share[TECH_NEW] - county_share[TECH_OLD]
print("Share of TECH Clean projects by county (%), top 15 counties by new-data share:")
display(county_share.sort_values(TECH_NEW, ascending=False).head(15).round(1).reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Current Model (`ashp_model_v1.5.1`) on New TECH Clean Data
# MAGIC
# MAGIC v1.5.1 was trained on the 2024-03-19 pull, so none of the new projects were in its training data.
# MAGIC
# MAGIC **Dollar basis.** `project_cost_adjusted` scales each project to the *latest* producer price index (PPI)
# MAGIC available when the features table was built. v1.5.1 learned costs in its own (older) PPI dollars, while this
# MAGIC branch's targets are in newer PPI dollars. Inflation alone would then make v1.5.1 look like it under-predicts.
# MAGIC We report metrics both as-is and with v1.5.1's predictions rescaled to this branch's PPI basis. The rescaled
# MAGIC version is the fair one, and matches how v1.5.1 would perform after re-running the pipeline without
# MAGIC retraining.

# COMMAND ----------

v151 = load_logged_model(V151_RUN_NAME)
print(f"v1.5.1 run {v151['run_id']}; features: {v151['features']}")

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

# All TECH Clean rows, model-ready for v1.5.1, with predictions in both dollar bases
tech_scored = model_ready(ashp_raw_pd[ashp_raw_pd["group"].isin([TECH_OLD, TECH_NEW])], v151["features"])
v151_preds_raw = predict(v151, tech_scored)
v151_preds_aligned = predict(v151, tech_scored, scale=ppi_scale)
tech_scored = tech_scored.join(v151_preds_aligned)

new_mask = tech_scored["group"] == TECH_NEW
new_scored = tech_scored[new_mask]
print(f"Model-ready new TECH Clean projects: {len(new_scored)}")

v151_logged = v151["run"].data.metrics
v151_eval = pd.DataFrame(
    [
        {
            "evaluation": "Logged val metrics (2024 random holdout)",
            "n": len(v151["logged_predictions"]),
            "MAE": v151_logged.get("val_mae"),
            "MDAPE": v151_logged.get("val_mdape"),
            "RMSE": v151_logged.get("val_rmse"),
        },
        {
            "evaluation": "New TECH Clean, as-is (v1.5.1 PPI dollars)",
            **compute_metrics(
                new_scored[TARGET],
                v151_preds_raw.loc[new_scored.index, "predicted"],
                v151_preds_raw.loc[new_scored.index, "lower"],
                v151_preds_raw.loc[new_scored.index, "upper"],
            ),
        },
        {
            "evaluation": "New TECH Clean, PPI-aligned",
            **compute_metrics(new_scored[TARGET], new_scored["predicted"], new_scored["lower"], new_scored["upper"]),
        },
    ]
).set_index("evaluation")
display(v151_eval.round(3).reset_index())

# COMMAND ----------

# Metrics by start year, PPI-aligned. Pre-cutoff TECH Clean rows mostly overlap v1.5.1's training data
# (in-sample), so they are a reference point, not a fair test.
by_year = (
    tech_scored.assign(start_year=tech_scored["start_date"].dt.year)
    .groupby("start_year")
    .apply(lambda g: pd.Series(compute_metrics(g[TARGET], g["predicted"], g["lower"], g["upper"])))
)
display(by_year.round(3).reset_index())

# COMMAND ----------

fig, (ax_scatter, ax_time) = plt.subplots(1, 2, figsize=(14, 5))

ax_scatter.scatter(
    new_scored[TARGET], new_scored["predicted"], s=10, alpha=0.3, lw=0, color=GROUP_COLORS[TECH_NEW], label=TECH_NEW
)
lim = [0, max(new_scored[TARGET].max(), new_scored["predicted"].max())]
ax_scatter.plot(lim, lim, color="#888888", lw=1, ls="--", label="predicted = actual")
ax_scatter.set(
    xlabel="Actual adjusted cost ($)",
    ylabel="v1.5.1 predicted median ($, PPI-aligned)",
    title="v1.5.1 on new TECH Clean projects",
)
ax_scatter.legend(frameon=False, loc="upper left", fontsize=8)

residuals_q = (
    tech_scored.assign(
        quarter=tech_scored["start_date"].dt.to_period("Q").dt.to_timestamp(),
        residual=tech_scored[TARGET] - tech_scored["predicted"],
    )
    .groupby("quarter")["residual"]
    .agg(median="median", p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75), n="size")
    .reset_index()
)
residuals_q = residuals_q[residuals_q["n"] >= MIN_BIN_COUNT]
ax_time.fill_between(
    residuals_q["quarter"], residuals_q["p25"], residuals_q["p75"], color=GROUP_COLORS[TECH_OLD], alpha=0.15, lw=0
)
ax_time.plot(residuals_q["quarter"], residuals_q["median"], color=GROUP_COLORS[TECH_OLD], lw=2, marker="o", ms=5)
ax_time.axhline(0, color="#888888", lw=1)
ax_time.axvline(CUTOFF_DATE, color="#555555", ls="--", lw=1)
ax_time.set(
    xlabel="Project start quarter",
    ylabel="Actual - predicted ($)",
    title="v1.5.1 residuals over time (median, 25th-75th pct.)",
)
ax_time.text(CUTOFF_DATE, ax_time.get_ylim()[1], "  new data →", va="top", fontsize=9, color="#555555")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. `ashp_model_v1.6.0_all_data`: Logged Metrics
# MAGIC
# MAGIC Trained on all TECH Clean (including the new batch) + MassSave data. Metrics are on its own random 20% holdout,
# MAGIC which mixes old and new projects.

# COMMAND ----------

v160_all = load_logged_model(V160_ALL_RUN_NAME)
show_logged_run(v160_all)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. `ashp_model_v1.6.0_recent_data`: Logged Metrics
# MAGIC
# MAGIC Trained on TECH Clean projects from 2023 onward plus MassSave projects from 2017 onward. MassSave data is all
# MAGIC pre-2023, but is kept for geographic diversity and to hedge against biases in TECH Clean. Metrics are on its own
# MAGIC random 20% holdout of that filtered data (2023+ TECH Clean and 2017+ MassSave).

# COMMAND ----------

v160_recent = load_logged_model(V160_RECENT_RUN_NAME)
show_logged_run(v160_recent)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Logged metrics side by side
# MAGIC
# MAGIC **These are not directly comparable.** Each model is scored on a different holdout (v1.5.1: a 2024 mix of
# MAGIC MassSave + TECH Clean; v1.6.0 all data: a mix of MassSave + all TECH Clean; v1.6.0 recent: a mix of 2017+
# MAGIC MassSave + 2023+ TECH Clean), and v1.5.1's numbers are in older PPI dollars. Section 5 gives the like-for-like comparison.

# COMMAND ----------

display(logged_metrics_table([v151, v160_all, v160_recent]).round(3).reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Like-for-Like Comparison on Held-Out New Projects
# MAGIC
# MAGIC We can't score the v1.6.0 models on *all* new data, because most of it was in their training sets. Instead we
# MAGIC rebuild each v1.6.0 model's exact test split (same preprocessing, `train_test_split(test_size=0.2,
# MAGIC random_state=42)`). We check the rebuild against the logged `predictions.csv`, then score all three models
# MAGIC on the new projects in that holdout:
# MAGIC - **Holdout A**: new projects in `v1.6.0_all_data`'s test set (unseen by v1.5.1 and v1.6.0_all_data, but
# MAGIC   possibly in v1.6.0_recent_data's training set).
# MAGIC - **Holdout B**: new projects in `v1.6.0_recent_data`'s test set (unseen by v1.5.1 and v1.6.0_recent_data, but
# MAGIC   possibly in v1.6.0_all_data's training set).
# MAGIC - **Holdout A ∩ B**: new projects in both test sets, unseen by all three models. This is the only fully fair
# MAGIC   three-way comparison, but it is small (~4% of new data).
# MAGIC
# MAGIC v1.5.1's predictions are PPI-aligned, as in Section 2.

# COMMAND ----------


def rebuild_holdout(info: dict, raw_pd: pd.DataFrame) -> pd.DataFrame:
    """
    Rebuild a model's test split and verify it against the run's logged `predictions.csv`.

    Parameters
    ----------
    info : dict
        Output of `load_logged_model`.
    raw_pd : pandas.DataFrame
        The training rows exactly as passed to the training script (same row order), before preprocessing.

    Returns
    -------
    pandas.DataFrame or None
        Model-ready test rows in the logged order, or None if the rebuild does not match the logged predictions.
    """
    data = model_ready(raw_pd, info["features"])
    _, X_test, _, y_test = train_test_split(
        data[info["features"]], data[TARGET], test_size=TEST_SIZE, random_state=SPLIT_RANDOM_STATE, shuffle=True
    )
    logged = info["logged_predictions"]
    matches = len(logged) == len(y_test) and np.allclose(logged["actual"].to_numpy(), y_test.to_numpy())
    if not matches:
        print(
            f"WARNING: rebuilt holdout for {info['run_name']} does not match logged predictions "
            f"(rebuilt n={len(y_test)}, logged n={len(logged)}). The training table may have been rewritten "
            "since training, or the training filter differs. Skipping this holdout."
        )
        return None
    # Extra check: the model reproduces its own logged predictions on the rebuilt rows
    preds = np.asarray(info["model"].predict(X_test), dtype=float).ravel()
    assert np.allclose(preds, logged["predicted"].to_numpy()), "Model predictions differ from logged predictions"
    print(f"Rebuilt holdout for {info['run_name']}: n={len(y_test)} (matches logged predictions)")
    return data.loc[X_test.index]


holdout_all = rebuild_holdout(v160_all, ashp_raw_pd)
holdout_recent = rebuild_holdout(v160_recent, filter_recent_training_data(ashp_raw_pd))

# COMMAND ----------

# All three models should use the same features, so one set of model-ready rows works for all of them
for info in [v160_all, v160_recent]:
    assert set(info["features"]) == set(v151["features"]), f"{info['run_name']} uses different features than v1.5.1"

holdouts = {}
if holdout_all is not None:
    holdouts["A: new projects in v1.6.0_all_data holdout"] = holdout_all.index[holdout_all["group"] == TECH_NEW]
if holdout_recent is not None:
    holdouts["B: new projects in v1.6.0_recent_data holdout"] = holdout_recent.index[
        holdout_recent["group"] == TECH_NEW
    ]
if holdout_all is not None and holdout_recent is not None:
    holdouts["A ∩ B: unseen by all three models"] = holdouts["A: new projects in v1.6.0_all_data holdout"].intersection(
        holdouts["B: new projects in v1.6.0_recent_data holdout"]
    )

# Score every model on every new TECH Clean row that any model can score
all_new = model_ready(ashp_raw_pd[ashp_raw_pd["group"] == TECH_NEW], v151["features"])
model_scales = [(v151, ppi_scale), (v160_all, 1.0), (v160_recent, 1.0)]
predictions = {info["run_name"]: predict(info, all_new, scale=scale) for info, scale in model_scales}

comparison_rows = []
for holdout_name, idx in holdouts.items():
    idx = idx.intersection(all_new.index)
    y = all_new.loc[idx, TARGET]
    for model_name, preds in predictions.items():
        p = preds.loc[idx]
        ci_low, ci_high = bootstrap_mae_ci(y, p["predicted"]) if len(idx) else (np.nan, np.nan)
        comparison_rows.append(
            {
                "holdout": holdout_name,
                "model": model_name,
                **compute_metrics(y, p["predicted"], p["lower"], p["upper"]),
                "MAE_95ci_low": ci_low,
                "MAE_95ci_high": ci_high,
            }
        )
comparison = pd.DataFrame(comparison_rows)
display(comparison.round(3))

# COMMAND ----------

plot_df = comparison.copy()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric in zip(axes, ["MAE", "MDAPE", "RMSE"]):
    sns.barplot(
        data=plot_df,
        x="holdout",
        y=metric,
        hue="model",
        palette=MODEL_COLORS,
        errorbar=None,
        saturation=1,
        ax=ax,
        edgecolor="white",
        linewidth=2,
    )
    if metric == "MAE":
        # Bootstrap 95% CI whiskers, drawn on each bar
        for container, model_name in zip(ax.containers, plot_df["model"].unique()):
            rows = plot_df[plot_df["model"] == model_name]
            for bar, (_, row) in zip(container, rows.iterrows()):
                x = bar.get_x() + bar.get_width() / 2
                ax.plot([x, x], [row["MAE_95ci_low"], row["MAE_95ci_high"]], color="#333333", lw=1)
    ax.set(xlabel="", title=f"{metric}" + (" (95% bootstrap CI)" if metric == "MAE" else ""))
    ax.set_xticks(ax.get_xticks(), [h.split(":")[0] for h in plot_df["holdout"].unique()])
    if ax is not axes[0]:
        ax.get_legend().remove()
axes[0].legend(title=None, frameon=False, fontsize=8)
plt.suptitle("Model comparison on held-out new TECH Clean projects (lower is better)")
plt.tight_layout()
plt.show()
