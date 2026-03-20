# Real-Time Agentic Data Pipeline — Azure Databricks

A production-grade proof of concept demonstrating a **greenfield data platform** built on Azure Databricks with:

- **PySpark Structured Streaming** — sub-10-minute data freshness for financial transaction data
- **Delta Lake medallion architecture** — Bronze / Silver / Gold zones with ACID guarantees and time-travel
- **Agentic AI quality monitoring** — LangChain + Azure OpenAI agent that auto-diagnoses data anomalies and generates natural-language root-cause reports
- **Test-Driven Development (TDD)** — all transform functions written test-first with pytest (90%+ coverage)
- **CI/CD pipeline** — GitHub Actions with coverage-gated deployment

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         Azure Data Platform                          │
│                                                                      │
│  Event Hubs / CSV    ──►  BRONZE (raw Delta)                         │
│  (financial txns)         - Structured Streaming ingestion            │
│                           - Schema validation, bad record quarantine  │
│                                    │                                  │
│                                    ▼                                  │
│                          SILVER (clean Delta)                         │
│                           - PySpark transforms (TDD-first)            │
│                           - Type coercion, deduplication              │
│                           - Derived fields (gross/net/margin)         │
│                                    │                                  │
│                                    ▼                                  │
│                          GOLD (aggregated Delta)                      │
│                           - Daily revenue by category                 │
│                           - Customer lifetime value                   │
│                           - Real-time serving for BI dashboards       │
│                                    │                                  │
│                                    ▼                                  │
│                    ┌───────────────────────────────┐                  │
│                    │   Agentic Quality Monitor      │                  │
│                    │   (LangChain + Azure OpenAI)  │                  │
│                    │                               │                  │
│                    │  1. Detect anomalies in Gold  │                  │
│                    │  2. Query Silver for context  │                  │
│                    │  3. Generate root-cause report │                  │
│                    │  4. Post to Teams / email     │                  │
│                    └───────────────────────────────┘                  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Key Technical Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Stream ingestion | PySpark Structured Streaming | Sub-10-min latency from Event Hubs |
| Bronze layer | Delta Lake (ADLS Gen2) | Raw landing with bad record quarantine |
| Silver layer | PySpark transforms (TDD) | Clean, typed, deduplicated transactions |
| Gold layer | Delta aggregations | Pre-aggregated BI serving tables |
| Agentic monitor | LangChain + Azure OpenAI (GPT-4o) | Auto-diagnose anomalies, narrate root cause |
| Orchestration | Databricks Jobs (multi-task) | Pipeline scheduling and dependency management |
| Infrastructure | Terraform | Cluster config, ADLS Gen2 storage provisioning |
| CI/CD | GitHub Actions | pytest coverage gate (≥90%), lint, deploy |

---

## TDD Approach

Every transform function follows the test-first discipline:

1. **Write failing test** — define expected input/output behaviour with pytest
2. **Implement minimal code** — make the test pass
3. **Refactor** — clean up while keeping tests green
4. **CI gate** — GitHub Actions blocks merge if coverage drops below 90%

```
tests/
├── test_clean_transactions.py   # 12 test cases for PySpark transform logic
├── test_validate_quality.py     # 6 test cases for DQ rule engine
└── test_agentic_monitor.py      # 5 test cases for agent tool functions (mocked LLM)
```

---

## Agentic Quality Monitor

The `AnomalyDiagnosisAgent` uses LangChain with Azure OpenAI to:

1. **Detect** — runs DQ rules against Gold layer and identifies violations
2. **Investigate** — uses LangChain tools to query Silver layer for upstream context
3. **Diagnose** — reasons through root cause using Chain-of-Thought prompting
4. **Report** — outputs a structured natural-language report with recommended remediation

```python
agent = AnomalyDiagnosisAgent(llm=azure_openai_llm, tools=[query_silver_tool, get_schema_tool])
report = agent.diagnose(anomaly_summary)
# Returns: {"root_cause": "...", "affected_records": 1247, "recommendation": "..."}
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests with coverage
pytest tests/ -v --cov=transforms --cov-report=term-missing --cov-fail-under=90

# Lint
flake8 transforms/ --max-line-length=120

# Validate infrastructure
terraform -chdir=infrastructure plan
```

---

## Project Structure

```
lf-databricks-agentic-pipeline-poc/
├── transforms/
│   ├── clean_transactions.py    # Pure PySpark transforms (side-effect free, TDD)
│   ├── validate_quality.py      # Data quality rule engine
│   └── agentic_monitor.py       # LangChain agentic quality monitor
├── tests/
│   ├── test_clean_transactions.py
│   ├── test_validate_quality.py
│   └── test_agentic_monitor.py
├── notebooks/
│   ├── 01_bronze_ingestion.py   # Structured Streaming ingestion notebook
│   ├── 02_silver_transforms.py  # Silver layer transform notebook
│   ├── 03_gold_aggregations.py  # Gold aggregation notebook
│   └── 04_agentic_quality.py    # Agentic monitor notebook
├── infrastructure/
│   ├── databricks_cluster.tf    # Cluster config (auto-scaling, spot instances)
│   └── storage.tf               # ADLS Gen2 + Delta Lake storage
├── .github/workflows/ci.yml     # GitHub Actions CI: pytest + coverage + lint
├── requirements.txt
├── Makefile
└── README.md
```
