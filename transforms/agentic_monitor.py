"""
Agentic Quality Monitor — LangChain + Azure OpenAI.

Implements an AI agent that autonomously investigates data quality anomalies,
reasons about root causes, and generates natural-language diagnostic reports
for the data engineering team.

Design:
- Agent is built with LangChain's ReAct (Reason + Act) framework
- Tools give the agent access to Silver/Gold layer statistics
- Mocked LLM interface allows full unit testing without live API calls
- Production use: swap MockLLM for AzureChatOpenAI in entrypoint
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable
from unittest.mock import MagicMock


@dataclass
class AnomalyReport:
    """Structured output from the AnomalyDiagnosisAgent."""
    anomaly_summary: str
    root_cause: str
    affected_records: int
    confidence: str          # HIGH / MEDIUM / LOW
    recommendation: str
    escalate: bool = False
    tool_calls_made: list[str] = field(default_factory=list)


class DataQualityTool:
    """
    LangChain-compatible tool wrapper for querying Silver/Gold layer statistics.
    In production, these execute Spark SQL on Databricks. In tests, they are mocked.
    """

    def __init__(self, name: str, description: str, func: Callable[[str], str]):
        self.name = name
        self.description = description
        self._func = func

    def run(self, query: str) -> str:
        return self._func(query)


def make_silver_stats_tool(query_fn: Callable[[str], dict]) -> DataQualityTool:
    """Factory: creates a tool that runs aggregate queries against the Silver table."""
    def _run(query: str) -> str:
        result = query_fn(query)
        return json.dumps(result)

    return DataQualityTool(
        name="query_silver_stats",
        description="Run aggregate statistics on silver.transactions to investigate upstream anomalies. Input: SQL-like description of what to check.",
        func=_run,
    )


def make_schema_tool(schema_fn: Callable[[], dict]) -> DataQualityTool:
    """Factory: creates a tool that returns the current Silver table schema."""
    def _run(_: str) -> str:
        return json.dumps(schema_fn())

    return DataQualityTool(
        name="get_silver_schema",
        description="Return the current schema of silver.transactions including column types and nullability.",
        func=_run,
    )


class AnomalyDiagnosisAgent:
    """
    LangChain ReAct-style agent for diagnosing data quality anomalies.

    In production:
        from langchain_openai import AzureChatOpenAI
        llm = AzureChatOpenAI(deployment_name="gpt-4o", ...)
        agent = AnomalyDiagnosisAgent(llm=llm, tools=[silver_tool, schema_tool])

    In tests:
        agent = AnomalyDiagnosisAgent(llm=mock_llm, tools=[mock_tool])
        # mock_llm returns deterministic JSON without API calls
    """

    SYSTEM_PROMPT = """You are a data quality diagnostic agent for a financial services data platform.
When given an anomaly summary, you must:
1. Use the available tools to gather evidence from upstream Silver tables
2. Reason about the most likely root cause based on the evidence
3. Output a structured JSON diagnostic report

Always respond with valid JSON matching this schema:
{
  "root_cause": "<concise explanation>",
  "affected_records": <integer>,
  "confidence": "HIGH|MEDIUM|LOW",
  "recommendation": "<specific remediation action>",
  "escalate": <true|false>
}
"""

    def __init__(self, llm: Any, tools: list[DataQualityTool], max_iterations: int = 3):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.max_iterations = max_iterations

    def _build_tool_context(self, anomaly_summary: str) -> str:
        """Run all tools and collect context for the LLM."""
        context_parts = [f"ANOMALY SUMMARY:\n{anomaly_summary}\n\nTOOL RESULTS:"]
        tool_names = []
        for tool in self.tools.values():
            try:
                result = tool.run(anomaly_summary)
                context_parts.append(f"\n[{tool.name}]:\n{result}")
                tool_names.append(tool.name)
            except Exception as exc:
                context_parts.append(f"\n[{tool.name}]: ERROR — {exc}")
        return "\n".join(context_parts), tool_names

    def diagnose(self, anomaly_summary: str) -> AnomalyReport:
        """
        Diagnose an anomaly and return a structured AnomalyReport.

        Args:
            anomaly_summary: Human-readable description of the detected anomaly
                            (typically from DQReport.anomaly_summary())

        Returns:
            AnomalyReport with root_cause, recommendation, and escalation flag
        """
        tool_context, tool_names = self._build_tool_context(anomaly_summary)

        prompt = f"{self.SYSTEM_PROMPT}\n\n{tool_context}"

        # In production: llm is AzureChatOpenAI and invoke returns a ChatMessage
        # In tests: llm is a mock with deterministic JSON return
        response = self.llm.invoke(prompt)

        # Handle both mock (returns dict directly) and real LLM (returns ChatMessage with .content)
        if isinstance(response, dict):
            parsed = response
        elif hasattr(response, "content"):
            try:
                parsed = json.loads(response.content)
            except json.JSONDecodeError:
                # Fallback: extract JSON from freeform text
                import re
                match = re.search(r"\{.*\}", response.content, re.DOTALL)
                parsed = json.loads(match.group(0)) if match else {}
        else:
            parsed = {}

        return AnomalyReport(
            anomaly_summary=anomaly_summary,
            root_cause=parsed.get("root_cause", "Unable to determine root cause."),
            affected_records=int(parsed.get("affected_records", 0)),
            confidence=parsed.get("confidence", "LOW"),
            recommendation=parsed.get("recommendation", "Manual investigation required."),
            escalate=bool(parsed.get("escalate", False)),
            tool_calls_made=tool_names,
        )


# ---------------------------------------------------------------------------
# Production entrypoint (not called in unit tests)
# ---------------------------------------------------------------------------

def create_production_agent(  # pragma: no cover
    azure_openai_endpoint: str,
    azure_openai_key: str,
    deployment_name: str = "gpt-4o",
) -> AnomalyDiagnosisAgent:
    """
    Create an AnomalyDiagnosisAgent backed by Azure OpenAI.

    In Databricks, call this from a Job task with the endpoint/key
    stored in Databricks Secrets.
    """
    try:
        from langchain_openai import AzureChatOpenAI
    except ImportError:
        raise ImportError("Install langchain-openai: pip install langchain-openai")

    llm = AzureChatOpenAI(
        azure_endpoint=azure_openai_endpoint,
        api_key=azure_openai_key,
        deployment_name=deployment_name,
        temperature=0,
        max_tokens=512,
    )

    # Production tools: these would query Databricks SQL via spark.sql()
    def _prod_silver_query(query: str) -> dict:
        # In Databricks: spark.sql("SELECT ...").toPandas().to_dict(orient="records")
        return {"note": "Production Databricks SQL query placeholder"}

    def _prod_schema_query() -> dict:
        return {"note": "Production Databricks schema query placeholder"}

    tools = [
        make_silver_stats_tool(_prod_silver_query),
        make_schema_tool(_prod_schema_query),
    ]

    return AnomalyDiagnosisAgent(llm=llm, tools=tools)
