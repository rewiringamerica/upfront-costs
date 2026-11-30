# Databricks notebook source
# MAGIC %md
# MAGIC
# MAGIC # Process TECH Clean CA Pricing Data
# MAGIC
# MAGIC ### Goal
# MAGIC Process pricing data from TECH Clean CA (most recent pull from TECH was 11/19/2026, at which point TECH had last updated its data 10/20/2026)
# MAGIC for use in upfront cost model training.
# MAGIC
# MAGIC ### Process
# MAGIC - Clean and standardize column names, replace null values, handle edges cases
# MAGIC - Ensure that no duplicate records are created
# MAGIC - Write to delta table
# MAGIC
# MAGIC ### Inputs
# MAGIC - `raw.upfront_costs.tech_working_dataset_single_family_2026_10_20`
# MAGIC
# MAGIC ### Outputs
# MAGIC - `processed.upfront_costs.techcleanca`

# COMMAND ----------

# MAGIC %md ### Set Up

# COMMAND ----------

# imports
import pyspark.sql.functions as F
from pyspark.sql.types import StringType

# internal
from dmlutils import data_cleaning_utils as dcutil
from dmlutils import hashutils, sparkdb
from dmlutils.constants import (
    HSPF_TO_HSPF2_DUCTED,
    HSPF_TO_HSPF2_DUCTLESS,
    SEER_TO_SEER2_DUCTED,
    SEER_TO_SEER2_DUCTLESS,
)

import src.globals as G
from src import util

# COMMAND ----------

dbutils.widgets.dropdown(
    "mode", "feature", ["feature", "main"]
)  # mode to read/write delta tables in (see `sparkdb.modify_db_table_name()`)
MODE = dbutils.widgets.get("mode")

# COMMAND ----------

# Load current release version to version feature table written at end of script
RELEASE_VERSION = util.get_release_version()

# COMMAND ----------

# MAGIC %md ### Load Data

# COMMAND ----------

# read in TECH Clean CA data
techcleanca_raw = spark.read.table("raw.upfront_costs.tech_working_dataset_single_family_2026_10_20")
techcleanca = dcutil.clean_colnames(techcleanca_raw)

# Nested geographies
nest_geo = spark.table("geographic_crosswalk.nested_geographies_2021")

# COMMAND ----------

# MAGIC %md ### Clean DataFrame

# COMMAND ----------

# standardize some columns for upfront cost training features
column_renaming_dict = {
    "customer_county": "county",
    "customer_city": "city",
    "installation_start_date": "start_date",
    "installation_end_date": "end_date",
    "total_living_floor_area_sq_ft": "square_footage",
    "total_project_cost_dollars": "project_cost_raw",
    "duct_replacement": "had_duct_replacement",
    "electrical_service_upgrade": "had_panel_upgrade",
}

cost_techcleanca = (
    techcleanca
    # Standardize column names
    .withColumnsRenamed(column_renaming_dict)
    # Fix formatting on start date column
    .withColumn("start_date", F.to_date("start_date", "M/d/yy"))
    .withColumn("end_date", F.to_date("end_date", "M/d/yy"))
    # Add some additional columns
    .withColumn("state_geoid", F.lit("06"))
    .withColumn("program", F.lit("TECH Clean CA"))
    .withColumn("is_cold_climate", F.lit(False))
    .withColumn("heat_pump_type", F.lit("Whole Home"))
    # both heat pump & heat pump water heater costs are in this dataframe, need to differentiate
    .withColumn(
        "product_type",
        F.when(
            F.col("program_name") == "TECH Clean California - Heat Pump Water Heating",
            F.lit("Heat Pump Water Heater"),
        ).otherwise(F.lit("Heat Pump HVAC")),
    )
    # NOTE: most HPWH projects have missing start dates, so use end date as a fallback
    .withColumn("year", F.coalesce(F.year(F.col("start_date")), F.year(F.col("end_date"))))
    .withColumn("month", F.coalesce(F.month(F.col("start_date")), F.month(F.col("end_date"))))
    # Handle one edge case where Huntington Beach Orange County is coded as "Huntington County"
    .withColumn(
        "county",
        F.when((F.col("county") == "Huntington County"), "Orange County").otherwise(F.col("county")),
    )
    # Create city_state combo
    .withColumn("city_state", F.concat(F.initcap(F.col("city")), F.lit(", "), F.lit("CA")))
    # NOTE: some more modern projects use HSPF2/SEER2 in place of HSPF/SEER.
    # Standardize to HSPF/SEER.
    .withColumn(
        "hspf_region_iv",
        F.coalesce(
            F.col("hspf_region_iv"),
            F.when(F.col("ducted"), F.col("hspf2_region_iv") / HSPF_TO_HSPF2_DUCTED).when(
                ~F.col("ducted"), F.col("hspf2_region_iv") / HSPF_TO_HSPF2_DUCTLESS
            ),
        ),
    )
    .withColumn(
        "seer",
        F.coalesce(
            F.col("seer"),
            F.when(F.col("ducted"), F.col("seer2") / SEER_TO_SEER2_DUCTED).when(
                ~F.col("ducted"), F.col("seer2") / SEER_TO_SEER2_DUCTLESS
            ),
        ),
    )
)

# Replace null values
# Define values to replace with null
values_to_replace = ["Removed during QA", "", " ", "Not provided"]

# Replace the specified values with null for string columns
cost_techcleanca = cost_techcleanca.replace(
    values_to_replace,
    None,
    subset=[c for c in cost_techcleanca.columns if cost_techcleanca.schema[c].dataType == StringType()],
)

# Join county names to county geoids
cost_techcleanca_county_geoid = cost_techcleanca.withColumn(
    "county_name", F.regexp_replace(F.col("county"), " County", "")
).join(
    (nest_geo.where(F.col("state_abbr") == "CA").select("county_name", "county_geoid").distinct()),
    on="county_name",
)

# COMMAND ----------

# MAGIC %md ### Check and Write Out Data

# COMMAND ----------

# Create a hash ID to uniquely identify projects
cost_techcleanca_geo = hashutils.add_id_hash_col(
    cost_techcleanca_county_geoid, cost_techcleanca_county_geoid.columns, True
)

# COMMAND ----------

# DBTITLE 1,(building id, project, fuel, end use)-level savings table
sparkdb.write_delta_table(
    df=cost_techcleanca_geo,
    db_table_name="processed.upfront_costs.techcleanca",
    mode=MODE,
    release_version=RELEASE_VERSION,
)
