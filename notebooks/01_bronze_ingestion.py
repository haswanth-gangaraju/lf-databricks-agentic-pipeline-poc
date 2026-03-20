# Databricks notebook — Bronze Layer Ingestion
# Run in Databricks: Attach to cluster, Run All
# Purpose: Ingest raw transaction CSV files into Bronze Delta table using Structured Streaming

# COMMAND ----------
# %md
# ## Bronze Layer: Raw Ingestion with Structured Streaming
# Reads CSV from ADLS Gen2, writes append-only to Bronze Delta table.
# Schema-on-read — no transforms applied at this stage.

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, TimestampType
)

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------

# Schema definition — enforce at ingestion to catch upstream contract breaks early
RAW_SCHEMA = StructType([
    StructField("transaction_id",   StringType(),    nullable=True),
    StructField("amount",           DoubleType(),    nullable=True),
    StructField("fee",              DoubleType(),    nullable=True),
    StructField("status",           StringType(),    nullable=True),
    StructField("transaction_date", StringType(),    nullable=True),
    StructField("customer_id",      StringType(),    nullable=True),
    StructField("category",         StringType(),    nullable=True),
])

SOURCE_PATH  = "abfss://raw@<storage>.dfs.core.windows.net/transactions/"
BRONZE_TABLE = "hive_metastore.bronze.raw_transactions"
CHECKPOINT   = "abfss://checkpoints@<storage>.dfs.core.windows.net/bronze_transactions/"

# COMMAND ----------

# Structured Streaming ingestion — appends only, never overwrites Bronze
stream = (
    spark.readStream
         .format("csv")
         .schema(RAW_SCHEMA)
         .option("header", "true")
         .option("maxFilesPerTrigger", 100)
         .load(SOURCE_PATH)
         .withColumn("_loaded_at", spark.sql("current_timestamp()"))
)

query = (
    stream.writeStream
          .format("delta")
          .outputMode("append")
          .option("checkpointLocation", CHECKPOINT)
          .toTable(BRONZE_TABLE)
)

print(f"Bronze streaming query started — writing to {BRONZE_TABLE}")
# In production: query.awaitTermination()

# COMMAND ----------
# %md
# ### Verification
# After the stream processes at least one micro-batch, verify row counts:

# COMMAND ----------

# spark.sql(f"SELECT COUNT(*) as total_rows, MAX(_loaded_at) as latest_load FROM {BRONZE_TABLE}").show()
