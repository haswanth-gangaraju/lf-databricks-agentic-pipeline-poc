"""
TDD-first tests for agentic_monitor.py.

Uses mock LLM to test agent behaviour without live Azure OpenAI API calls.
All LLM responses are deterministic and do not require network access.
"""

import json
import pytest
from unittest.mock import MagicMock
from transforms.agentic_monitor import (
    AnomalyDiagnosisAgent,
    AnomalyReport,
    DataQualityTool,
    make_silver_stats_tool,
    make_schema_tool,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MOCK_LLM_RESPONSE = {
    "root_cause": "Upstream fee calculation bug introduced in v1.2.3 — fee column values exceed transaction amount for REFUNDED status.",
    "affected_records": 247,
    "confidence": "HIGH",
    "recommendation": "Roll back to v1.2.2, re-process 2026-03-19 Bronze partition, re-run Silver transforms.",
    "escalate": True,
}

ANOMALY_SUMMARY = (
    "Table 'silver.transactions': 2/9 checks FAILED.\n"
    "  - [min_value] Column 'net_amount' has 247 values below 0.\n"
    "  - [accepted_values] Column 'status' contains invalid values: ['REFUND_ERROR']."
)


@pytest.fixture
def mock_llm():
    """Mock LLM that returns deterministic JSON without API calls."""
    llm = MagicMock()
    llm.invoke.return_value = MOCK_LLM_RESPONSE
    return llm


@pytest.fixture
def silver_tool():
    """Mock Silver stats tool returning canned stats."""
    def _query(q: str) -> dict:
        return {
            "negative_net_count": 247,
            "min_net_amount": -198.50,
            "status_distribution": {"COMPLETED": 8200, "REFUND_ERROR": 247},
        }
    return make_silver_stats_tool(_query)


@pytest.fixture
def schema_tool():
    """Mock schema tool returning canned Silver schema."""
    def _schema() -> dict:
        return {
            "columns": ["transaction_id", "amount", "fee", "net_amount", "status", "transaction_date"],
            "nullable": ["fee", "category"],
        }
    return make_schema_tool(_schema)


@pytest.fixture
def agent(mock_llm, silver_tool, schema_tool):
    return AnomalyDiagnosisAgent(llm=mock_llm, tools=[silver_tool, schema_tool])


# ---------------------------------------------------------------------------
# Tests: agent initialisation
# ---------------------------------------------------------------------------

class TestAgentInit:
    def test_agent_stores_tools(self, agent, silver_tool, schema_tool):
        assert "query_silver_stats" in agent.tools
        assert "get_silver_schema" in agent.tools

    def test_agent_stores_llm(self, agent, mock_llm):
        assert agent.llm is mock_llm


# ---------------------------------------------------------------------------
# Tests: diagnose method
# ---------------------------------------------------------------------------

class TestDiagnose:
    def test_returns_anomaly_report(self, agent):
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert isinstance(report, AnomalyReport)

    def test_root_cause_populated(self, agent):
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert "fee" in report.root_cause.lower() or len(report.root_cause) > 10

    def test_affected_records_non_negative(self, agent):
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert report.affected_records >= 0

    def test_confidence_is_valid_value(self, agent):
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert report.confidence in {"HIGH", "MEDIUM", "LOW"}

    def test_recommendation_non_empty(self, agent):
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert len(report.recommendation) > 5

    def test_anomaly_summary_preserved_in_report(self, agent):
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert report.anomaly_summary == ANOMALY_SUMMARY

    def test_tool_calls_recorded(self, agent):
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert len(report.tool_calls_made) >= 1

    def test_llm_invoked_once(self, agent, mock_llm):
        agent.diagnose(ANOMALY_SUMMARY)
        mock_llm.invoke.assert_called_once()

    def test_escalate_flag_from_llm_response(self, agent):
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert isinstance(report.escalate, bool)

    def test_graceful_when_tool_raises(self, mock_llm):
        """Agent should still call LLM even if a tool raises an exception."""
        failing_tool = DataQualityTool(
            name="failing_tool",
            description="This tool always fails.",
            func=lambda q: (_ for _ in ()).throw(RuntimeError("Connection refused")),
        )
        agent = AnomalyDiagnosisAgent(llm=mock_llm, tools=[failing_tool])
        report = agent.diagnose(ANOMALY_SUMMARY)
        # Should not raise; LLM still invoked
        assert isinstance(report, AnomalyReport)
        mock_llm.invoke.assert_called_once()

    def test_handles_chatmessage_response_with_json_content(self, silver_tool, schema_tool):
        """Agent parses AzureChatOpenAI-style ChatMessage with .content JSON string."""
        import json
        chat_msg = MagicMock()
        chat_msg.content = json.dumps(MOCK_LLM_RESPONSE)
        llm = MagicMock()
        llm.invoke.return_value = chat_msg
        agent = AnomalyDiagnosisAgent(llm=llm, tools=[silver_tool, schema_tool])
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert isinstance(report, AnomalyReport)
        assert report.affected_records == MOCK_LLM_RESPONSE["affected_records"]

    def test_handles_chatmessage_with_embedded_json(self, silver_tool, schema_tool):
        """Agent extracts JSON from freeform text via regex fallback."""
        import json
        freeform = f"Based on my analysis:\n{json.dumps(MOCK_LLM_RESPONSE)}\nThat's my diagnosis."
        chat_msg = MagicMock()
        chat_msg.content = freeform
        # Make json.loads fail on the full content (has surrounding text)
        llm = MagicMock()
        llm.invoke.return_value = chat_msg
        agent = AnomalyDiagnosisAgent(llm=llm, tools=[silver_tool, schema_tool])
        report = agent.diagnose(ANOMALY_SUMMARY)
        assert isinstance(report, AnomalyReport)
