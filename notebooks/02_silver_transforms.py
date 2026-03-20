# Databricks notebook — Silver Layer Transforms
# Run in Databricks: Attach to cluster, Run All
# Purpose: Apply TDD-validated clean_transactions() transform to Bronze data

# COMMAND ----------
# %md
# ## Silver Layer: TDD-Validated Transforms
# All business logic lives in `transforms/clean_transactions.py` and is
# unit-tested locally (57 tests, 94% coverage) before being invoked here.
# This notebook is a thin orchestration wrapper.

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/haswanth-gangaraju/lf-databricks-agentic-pipeline-poc")

from pyspark.sql import SparkSession
import pandas as pd
from transforms.clean_transactions import clean_transactions

spark = SparkSession.builder.getOrCreate()

BRONZE_TABLE = "hive_metastore.bronze.raw_transactions"
SILVER_TABLE = "hive_metastore.silver.transactions"

# COMMAND ----------
# %md
# ### 1. Read from Bronze

# COMMAND ----------

bronze_df = spark.table(BRONZE_TABLE).toPandas()
print(f"Bronze rows read: {len(bronze_df)}")

# COMMAND ----------
# %md
# ### 2. Apply TDD-validated transforms

# COMMAND ----------

silver_df, report = clean_transactions(bronze_df)

print(f"TransformReport:")
print(f"  Input rows      : {report.input_rows}")
print(f"  Output rows     : {report.output_rows}")
print(f"  Nulls dropped   : {report.nulls_dropped}")
print(f"  Duplicates rm   : {report.duplicates_removed}")
print(f"  Negatives filt  : {report.negatives_filtered}")
print(f"  Type errors     : {report.type_errors}")

# COMMAND ----------
# %md
# ### 3. Write to Silver Delta

# COMMAND ----------

silver_spark_df = spark.createDataFrame(silver_df)

(
    silver_spark_df.write
                   .format("delta")
                   .mode("overwrite")
                   .option("overwriteSchema", "true")
                   .saveAsTable(SILVER_TABLE)
)

print(f"Silver table written: {SILVER_TABLE} ({len(silver_df)} rows)")

# COMMAND ----------
# %md
# ### 4. Quick verification

# COMMAND ----------

# spark.sql(f"""
#   SELECT status, COUNT(*) as cnt, ROUND(AVG(net_amount), 2) as avg_net
#   FROM {SILVER_TABLE}
#   GROUP BY status ORDER BY cnt DESC
# """).show()
