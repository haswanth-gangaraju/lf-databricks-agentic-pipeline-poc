# Databricks notebook — Agentic Quality Monitor
# Purpose: Run DQ validation on Silver/Gold, trigger AI agent if anomalies detected

# COMMAND ----------
# %md
# ## Agentic Quality Monitor
# 1. Runs rule-based DQ checks (validate_quality.py) on Silver and Gold tables
# 2. If anomalies detected → invokes AnomalyDiagnosisAgent (LangChain + Azure OpenAI)
# 3. Outputs a structured diagnostic report with root cause and remediation steps

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/haswanth-gangaraju/lf-databricks-agentic-pipeline-poc")

from pyspark.sql import SparkSession
import pandas as pd

from transforms.validate_quality import validate_silver_transactions, validate_gold_daily_revenue
from transforms.agentic_monitor import create_production_agent

spark = SparkSession.builder.getOrCreate()

SILVER_TABLE = "hive_metastore.silver.transactions"
GOLD_TABLE   = "hive_metastore.gold.daily_revenue_by_category"

# Azure OpenAI config — stored in Databricks Secrets
AZURE_ENDPOINT   = dbutils.secrets.get("kv-lf-poc", "azure-openai-endpoint")
AZURE_KEY        = dbutils.secrets.get("kv-lf-poc", "azure-openai-key")

# COMMAND ----------
# %md
# ### 1. DQ Validation — Silver

# COMMAND ----------

silver_pd = spark.table(SILVER_TABLE).toPandas()
silver_report = validate_silver_transactions(silver_pd)

print(silver_report.anomaly_summary())
print(f"Pass rate: {silver_report.pass_rate:.1%}")

# COMMAND ----------
# %md
# ### 2. DQ Validation — Gold

# COMMAND ----------

gold_pd = spark.table(GOLD_TABLE).toPandas()
gold_report = validate_gold_daily_revenue(gold_pd)

print(gold_report.anomaly_summary())

# COMMAND ----------
# %md
# ### 3. Agentic Diagnosis (triggered only on failure)

# COMMAND ----------

reports = [("silver.transactions", silver_report), ("gold.daily_revenue_by_category", gold_report)]
anomalous = [(name, r) for name, r in reports if r.has_failures]

if not anomalous:
    print("All DQ checks passed — no agentic diagnosis required.")
else:
    agent = create_production_agent(
        azure_openai_endpoint=AZURE_ENDPOINT,
        azure_openai_key=AZURE_KEY,
        deployment_name="gpt-4o",
    )

    for table_name, dq_report in anomalous:
        print(f"\n{'='*60}")
        print(f"Diagnosing anomalies in: {table_name}")
        print(f"{'='*60}")

        anomaly_report = agent.diagnose(dq_report.anomaly_summary())

        print(f"Root cause   : {anomaly_report.root_cause}")
        print(f"Affected rows: {anomaly_report.affected_records}")
        print(f"Confidence   : {anomaly_report.confidence}")
        print(f"Recommendation: {anomaly_report.recommendation}")
        print(f"Escalate     : {anomaly_report.escalate}")
        print(f"Tools used   : {', '.join(anomaly_report.tool_calls_made)}")

        if anomaly_report.escalate:
            # In production: send alert via Azure Logic Apps / Teams webhook
            print(f"\n[ALERT] Escalation required for {table_name}")
