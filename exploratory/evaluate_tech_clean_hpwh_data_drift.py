# Databricks notebook source
# MAGIC %md
# MAGIC # TECH Clean CA HPWH Data Drift
# MAGIC
# MAGIC ## Goal
# MAGIC We pulled a new batch of TECH Clean CA data last updated 10/20/26. We want to understand how the distribution of HPWH projects has shifted in the new batch relative to our existing data.
# MAGIC
# MAGIC Note that the most recent HPWH projects in our existing data are from September 2023 (this differs from the most recent HP projects around March 2024).
# MAGIC
# MAGIC ## Inputs
# MAGIC - `processed.upfront_costs.techcleanca`
# MAGIC - `test.upfront_costs.techcleanca_ryan_update_tech_clean_data`

# COMMAND ----------

# MAGIC %md
# MAGIC ### Setup

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd
import pyspark.sql.functions as F
import seaborn as sns

# COMMAND ----------

# MAGIC %md
# MAGIC ### Load data

# COMMAND ----------

HPWH_filter = F.col("product_type") == "Heat Pump Water Heater"
old_hpwh_data = spark.table("processed.upfront_costs.ashp_hpwh_training_features").filter(HPWH_filter)
new_hpwh_data = (
    spark.table("test.upfront_costs.ashp_hpwh_training_features_ryan_update_tech_clean_data")
    .filter(HPWH_filter)
    .withColumn(
        "post_cutoff",
        F.when((F.col("year") > 2023) | ((F.col("year") == 2023) & (F.col("month") >= 10)), True).otherwise(False),
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC Has any pre-2024 data changed in the new batch?

# COMMAND ----------

new_hpwh_data.groupBy("year", "post_cutoff").count().orderBy("year", "post_cutoff").display()
old_hpwh_data.groupBy("year").count().orderBy("year").display()

# COMMAND ----------

# MAGIC %md
# MAGIC It looks like there were some very minor tweaks to pre-cutoff data, but probably no big changes made to historical data.

# COMMAND ----------

new_hpwh_data_by_month = (
    new_hpwh_data.groupBy("year", "month")
    .agg(F.count("*").alias("Projects per month"))
    .withColumn(
        "date",
        F.to_date(
            F.concat(F.lit("01-"), F.col("month").cast("integer"), F.lit("-"), F.col("year").cast("integer")),
            "dd-M-yyyy",
        ),
    )
)
new_hpwh_data_by_month_pd = new_hpwh_data_by_month.toPandas()

# COMMAND ----------


fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(data=new_hpwh_data_by_month_pd, x="date", y="Projects per month")
ax.vlines(
    x=pd.to_datetime("2023-10-01").date(),
    ymin=0,
    ymax=1000,
    linestyles="dashed",
    colors="gray",
    label="Existing data cutoff",
)
ax.legend()

# COMMAND ----------

# MAGIC %md
# MAGIC What explains the massive increase in projects at the end of 2023 and cyclical pattern post-2024? I look into this more at the bottom of the notebook.

# COMMAND ----------

# Filter new data file to just new data (after the cutoff in our existing data).
new_hpwh_data = new_hpwh_data.filter(F.col("post_cutoff"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Analyze
# MAGIC
# MAGIC Our simple model currently takes the median of HPWH project costs for projects which replaced NG water heaters, so this is the primary quantity we're interested in.

# COMMAND ----------

old_hpwh_data.groupBy("previous_wh_fuel_type").count().orderBy(F.desc("count")).display()
new_hpwh_data.groupBy("previous_wh_fuel_type").count().orderBy(F.desc("count")).display()

# COMMAND ----------


def get_percentiles(df, groupby_cols, percentile_values=[0.25, 0.5, 0.75]):
    """
    Get the percentiles of "project_costs" grouped over `groupby_cols`.

    With one column for each of the percentiles p specified in percentile_values,
    named as "upfront_cost_{int(p*100)}percentile", unless p = .5 in which case it is
    named "upfront_cost_median".

    Args:
        df (pyspark.sql.dataframe.DataFrame): a PySpark dataframe with a project_cost column

    Returns
    -------
        df (pyspark.sql.dataframe.DataFrame): a PySpark dataframe with one column for each
            groupby col and for each percentile
    """
    # get the percentile estimates
    df_grouped = df.groupby(groupby_cols).agg(
        F.percentile_approx("project_cost_adjusted", percentile_values).alias("cost_percentiles")
    )
    # pull out one column for each percentile
    for i, p in enumerate(percentile_values):
        colname = "upfront_cost_median" if p == 0.5 else f"upfront_cost_{int(p*100)}percentile"
        df_grouped = df_grouped.withColumn(colname, df_grouped.cost_percentiles[i])

    return df_grouped.drop("cost_percentiles")


# COMMAND ----------

old_grouped_hpwh_cost_data = get_percentiles(
    df=(old_hpwh_data.filter(F.col("previous_wh_fuel_type").isin("Natural Gas", "Electric Resistance"))),
    groupby_cols=["previous_wh_fuel_type"],
    percentile_values=[0.2, 0.5, 0.8],
)
old_grouped_hpwh_cost_data.display()

# COMMAND ----------

new_grouped_hpwh_cost_data = get_percentiles(
    df=(new_hpwh_data.filter(F.col("previous_wh_fuel_type").isin("Natural Gas", "Electric Resistance"))),
    groupby_cols=["previous_wh_fuel_type"],
    percentile_values=[0.2, 0.5, 0.8],
)
new_grouped_hpwh_cost_data.display()

# COMMAND ----------

# MAGIC %md
# MAGIC It looks like HPWH project costs have been much higher since March 2024 than the prior range. How much is this a distributional shift vs some outliers?

# COMMAND ----------

new_hpwh_data_pd = new_hpwh_data.toPandas()
old_hpwh_data_pd = old_hpwh_data.toPandas()

# COMMAND ----------

fig, ax = plt.subplots(figsize=(8, 5))
sns.kdeplot(
    data=new_hpwh_data_pd, x="project_cost_adjusted", c="red", ax=ax, label=f"new (n={new_hpwh_data_pd.shape[0]:,})"
)
sns.kdeplot(
    data=old_hpwh_data_pd, x="project_cost_adjusted", c="blue", ax=ax, label=f"old (n={old_hpwh_data_pd.shape[0]:,})"
)
ax.legend()

# COMMAND ----------

# MAGIC %md
# MAGIC What other factors could be confounding this difference?

# COMMAND ----------

old_hpwh_data.agg(F.mean(F.col("had_panel_upgrade").cast("integer")), F.mean("sqft")).display()
new_hpwh_data.agg(F.mean(F.col("had_panel_upgrade").cast("integer")), F.mean("sqft")).display()

# COMMAND ----------

# MAGIC %md
# MAGIC To dig into more covariates we need to retrieve the processed data upstream of the training data table.

# COMMAND ----------

# Old processed data
old_processed_hpwh_data = spark.table("processed.upfront_costs.techcleanca").filter(HPWH_filter)
# New processed data
new_processed_hpwh_data = spark.table("test.upfront_costs.techcleanca_ryan_update_tech_clean_data").filter(
    (HPWH_filter) & ((F.col("year") > 2023) | ((F.col("year") == 2023) & (F.col("month") >= 10)))
)

# COMMAND ----------

# Covariate summary aggs
aggs = [
    F.mean("census_tract_median_household_income_dollars_thousands"),
    F.mean("year_built"),
    F.mean("panel_capacity_pre_install_amps"),
    F.mean("uniform_energy_factor"),
    F.mean("rated_storage_volume_gal"),
    F.mean("count_units_installed"),
    F.mean("hpwh_norm_cost_dollars_gal"),
    F.mean(F.col("emergency_replacement").cast("integer")).alias("emergency_replacement"),
]
old_processed_hpwh_data.agg(*aggs).display()
new_processed_hpwh_data.agg(*aggs).display()

# COMMAND ----------

# MAGIC %md
# MAGIC So on average these newer projects are installing slightly larger, more efficient HPWHs in slightly smaller homes with somewhat smaller electrical panels in poorer census tracts. A slightly larger proportion of projects were emergency replacements.
# MAGIC
# MAGIC Circling back to the strange pattern in HPWH projects over time from the start of the notebook - could this have to do with a shift in funding/funders?

# COMMAND ----------

funder_aggs = [
    F.sum("incentive_1_dollars").alias("sum_incentive_1"),
    F.mean("incentive_1_dollars").alias("mean_incentive_1"),
    F.count("*").alias("n_projects"),
]
processed_hpwh_data_grouped_funder = (
    spark.table("test.upfront_costs.techcleanca_ryan_update_tech_clean_data")
    .filter(HPWH_filter)
    .groupBy("year", "month", "incentive_1_funder")
    .agg(*funder_aggs)
    .withColumn(
        "date",
        F.to_date(
            F.concat(F.lit("01-"), F.col("month").cast("integer"), F.lit("-"), F.col("year").cast("integer")),
            "dd-M-yyyy",
        ),
    )
)
processed_hpwh_data_grouped_funder_pd = processed_hpwh_data_grouped_funder.toPandas()

# COMMAND ----------

fig, ax = plt.subplots(figsize=(10, 8), ncols=1, nrows=2)
sns.lineplot(
    data=processed_hpwh_data_grouped_funder_pd,
    x="date",
    y="n_projects",
    hue="incentive_1_funder",
    ax=ax[0],
)
ax[0].set_ylabel("Number of HPWH Projects per month")
ax[0].set_xlabel("")
ax[0].set_xticks([])

sns.lineplot(
    data=processed_hpwh_data_grouped_funder_pd,
    x="date",
    y="mean_incentive_1",
    hue="incentive_1_funder",
    ax=ax[1],
)
ax[1].set_ylabel("Mean HPWH Incentives per project")

# COMMAND ----------

# MAGIC %md
# MAGIC Interestingly, it looks like there was an increase in both TECH Clean-funded projects and a massive spike in SGIP-funded projects around the end of 2023. Incentives for the two programs have more or less been consistent over time. It's a little unclear why there as no TECH Clean spike in early 2025 and no SGIP spike in early 2026.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Conclusions and Implications for modeling
# MAGIC
# MAGIC Considering the comparative results in this analysis, we have to remember the context of our current model: we currently take a naive median of project costs from what is likely not a representative dataset of projects. So the fact that we see data drift in the new data batch doesn't necessarily mean that using the new data will introduce new bias into the model - as would be the classical concern when updating training data - OR that the new data necessarily encodes true, important underlying shifts in HPWH project costs over time. It might just be biased in a slightly different way.
# MAGIC
# MAGIC In general, my interpretations of these results are:
# MAGIC - There aren't clear data issues with the new TECH Clean HPWH data relative to our existing dataset, so using it is probably reasonable especially given that we're already planning to use the new TECH Clean HP data.
# MAGIC - The data drift underscores the potential value of using a more nuanced regression model that leverages some of the additional covariates in the TECH Clean HPWH data, such as tank size, efficiency, home sq ft, etc. We have good training data coverage for these variables and they're readily available in our prediction context (ResStock BEMs).
