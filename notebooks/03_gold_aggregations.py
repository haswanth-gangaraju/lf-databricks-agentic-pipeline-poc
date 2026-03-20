# Databricks notebook — Gold Layer Aggregations
# Purpose: Aggregate Silver transactions into Gold daily revenue by category

# COMMAND ----------
# %md
# ## Gold Layer: Daily Revenue Aggregations
# Produces the `gold.daily_revenue_by_category` table consumed by BI tools.

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as _sum, count, to_date

spark = SparkSession.builder.getOrCreate()

SILVER_TABLE = "hive_metastore.silver.transactions"
GOLD_TABLE   = "hive_metastore.gold.daily_revenue_by_category"

# COMMAND ----------

silver_df = spark.table(SILVER_TABLE)

gold_df = (
    silver_df
    .withColumn("transaction_date", to_date(col("transaction_date")))
    .groupBy("transaction_date", "category")
    .agg(
        _sum("net_amount").alias("total_revenue"),
        count("transaction_id").alias("transaction_count"),
    )
    .orderBy("transaction_date", "category")
)

# COMMAND ----------

(
    gold_df.write
           .format("delta")
           .mode("overwrite")
           .option("overwriteSchema", "true")
           .saveAsTable(GOLD_TABLE)
)

row_count = gold_df.count()
print(f"Gold table written: {GOLD_TABLE} ({row_count} rows)")

# COMMAND ----------
# %md
# ### Sample output

# COMMAND ----------

# spark.sql(f"""
#   SELECT transaction_date, category, ROUND(total_revenue, 2) as total_revenue, transaction_count
#   FROM {GOLD_TABLE}
#   ORDER BY transaction_date DESC, total_revenue DESC
#   LIMIT 20
# """).show()
