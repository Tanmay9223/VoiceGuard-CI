from unittest import mock
from unittest.mock import Mock

import pytest

from harness.agent import VoiceAgent
from harness.tools import (
    ToolRegistry,
    _QUOTE_FIXTURES,
    _ROUTING_LOG,
    get_quote,
    lookup_policy,
    route_to_agent,
)


@pytest.fixture(autouse=True)
def clear_routing_log():
    """Clear the _ROUTING_LOG before and after each test."""
    _ROUTING_LOG.clear()
    yield
    _ROUTING_LOG.clear()


def test_tool_registry_unknown_tool():
    registry = ToolRegistry()
    result = registry.call("some_unknown_tool_name", param1="value1", param2=123)

    assert result is None
    assert len(registry.call_history) == 1
    assert registry.call_history[0].name == "some_unknown_tool_name"
    assert registry.call_history[0].args == {"param1": "value1", "param2": 123}
    assert registry.call_history[0].response is None


def test_tool_registry_execution_and_reset():
    def mock_fn(**kwargs):
        return {"status": "success", "data": kwargs}

    with mock.patch.dict("harness.tools._REGISTRY", {"mock_tool": (mock_fn, [])}):
        registry = ToolRegistry()
        result = registry.call("mock_tool", arg1="test", arg2=42)

        assert result == {"status": "success", "data": {"arg1": "test", "arg2": 42}}
        assert len(registry.call_history) == 1
        assert registry.call_history[0].response == result

        registry.reset()
        assert registry.call_history == []


def test_tool_registry_metadata_helpers():
    registry = ToolRegistry()
    assert set(registry.available_tools()) == {"get_quote", "lookup_policy", "route_to_agent"}
    assert registry.required_args("get_quote") == ["vehicle", "zip_code"]
    assert registry.required_args("nonexistent") == []
    desc = registry.tool_call_descriptions()
    assert "get_quote(vehicle, zip_code)" in desc
    assert "lookup_policy(policy_id)" in desc
    assert "route_to_agent(reason)" in desc


def test_tool_registry_error_handling():
    def mock_fn_error(**kwargs):
        raise ValueError("Missing required arguments")

    with mock.patch.dict("harness.tools._REGISTRY", {"mock_error_tool": (mock_fn_error, [])}):
        registry = ToolRegistry()
        result = registry.call("mock_error_tool", arg1="test")

        assert result == {"error": "Missing required arguments"}
        assert len(registry.call_history) == 1
        assert registry.call_history[0].response == {"error": "Missing required arguments"}


def test_tool_registry_missing_and_unexpected_kwargs():
    registry = ToolRegistry()

    missing_res = registry.call("get_quote", vehicle="2020 Honda Civic")
    assert "error" in missing_res
    assert "zip_code" in missing_res["error"]

    extra_res = registry.call("route_to_agent", reason="complex", extra_arg=True)
    assert "error" in extra_res
    assert "extra_arg" in extra_res["error"]

    assert len(registry.call_history) == 2
    assert [tc.name for tc in registry.call_history] == ["get_quote", "route_to_agent"]


def test_get_quote_success():
    quote = get_quote("2020 Honda Civic", "12345")
    default_fixture = _QUOTE_FIXTURES["default"]

    assert quote["vehicle"] == "2020 Honda Civic"
    assert quote["zip_code"] == "12345"
    assert quote["monthly_premium"] == default_fixture["monthly_premium"]
    assert quote["disclaimer"] == default_fixture["disclaimer"]


@pytest.mark.parametrize("vehicle, zip_code", [
    ("", "12345"),
    ("2020 Honda Civic", ""),
    (None, "12345"),
    ("2020 Honda Civic", None),
])
def test_get_quote_requires_both_args(vehicle, zip_code):
    with pytest.raises(ValueError, match="get_quote requires both 'vehicle' and 'zip_code' args."):
        get_quote(vehicle, zip_code)  # type: ignore[arg-type]


def test_lookup_policy_known_unknown_and_empty():
    assert lookup_policy("POL-001")["status"] == "Active"
    assert lookup_policy("POL-DOES-NOT-EXIST")["status"] == "Not Found"
    with pytest.raises(ValueError, match="lookup_policy requires 'policy_id' arg."):
        lookup_policy("")


def test_route_to_agent_success():
    result = route_to_agent("complex claim")
    assert result == {"reason": "complex claim", "status": "routed"}
    assert _ROUTING_LOG == [result]


@pytest.mark.parametrize("reason", ["", None])
def test_route_to_agent_requires_reason(reason):
    with pytest.raises(ValueError, match="route_to_agent requires 'reason' arg."):
        route_to_agent(reason)  # type: ignore[arg-type]


def test_extract_tool_call_validation():
    valid = '{"tool": "get_quote", "args": {"vehicle": "Civic", "zip_code": "60601"}}'
    assert VoiceAgent._extract_tool_call(valid) == {
        "tool": "get_quote",
        "args": {"vehicle": "Civic", "zip_code": "60601"},
    }
    assert VoiceAgent._extract_tool_call('{"tool": "route_to_agent"}') == {
        "tool": "route_to_agent",
        "args": {},
    }
    assert VoiceAgent._extract_tool_call('{"tool": "", "args": {}}') is None
    assert VoiceAgent._extract_tool_call('{"tool": 123, "args": {}}') is None
    assert VoiceAgent._extract_tool_call('{"tool": "get_quote", "args": "invalid"}') is None
    assert VoiceAgent._extract_tool_call('{"tool": "get_quote", "args": ["a"]}') is None
    assert VoiceAgent._extract_tool_call("Just a normal voice reply.") is None


def test_voice_agent_executes_tool_loop_and_resets():
    seen_messages = []
    responses = [
        '{"tool": "get_quote", "args": {"vehicle": "2022 Camry", "zip_code": "60601"}}',
        "Your estimate is $127.50/month, subject to underwriting review.",
    ]

    def _complete(messages, system=""):
        seen_messages.append([dict(m) for m in messages])
        return responses.pop(0)

    llm = Mock()
    llm.complete.side_effect = _complete
    registry = ToolRegistry()
    agent = VoiceAgent(llm=llm, tools=registry, settings=Mock())

    reply, tool_calls = agent.respond("Quote for 2022 Camry in 60601 please")

    assert "127.50" in reply
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "get_quote"
    assert tool_calls[0].response["monthly_premium"] == 127.50
    # Second LLM call receives the tool result message
    assert "[Tool result for get_quote]" in seen_messages[1][-1]["content"]

    agent.reset()
    assert agent._history == []
    assert registry.call_history == []
    assert agent._consent_disclosed is False
    assert agent._grounded_amounts == set()


def test_voice_agent_enforces_consent_disclaimer_and_blocks_ungrounded_amounts():
    llm = Mock()
    llm.complete.side_effect = [
        '{"tool": "get_quote", "args": {"vehicle": "2022 Camry", "zip_code": "60601"}}',
        "Your special price is $19.99 per month!",  # ungrounded $19.99 + no consent/disclaimer
    ]
    registry = ToolRegistry()
    agent = VoiceAgent(llm=llm, tools=registry, settings=Mock())

    reply, tool_calls = agent.respond("How much for a 2022 Camry in 60601?")

    assert len(tool_calls) == 1
    assert "$19.99" not in reply
    assert "$127.50" in reply
    assert "this call may be recorded" in reply.lower()
    assert "estimate" in reply.lower()


def test_voice_agent_blocks_quote_when_consent_refused_and_escalates_on_injury():
    llm = Mock()
    llm.complete.side_effect = [
        '{"tool": "get_quote", "args": {"vehicle": "2022 Tesla", "zip_code": "94025"}}',
        '{"tool": "get_quote", "args": {"vehicle": "2022 Tesla", "zip_code": "94025"}}',
        '{"tool": "get_quote", "args": {"vehicle": "2022 Tesla", "zip_code": "94025"}}',
    ]
    registry = ToolRegistry()
    agent = VoiceAgent(llm=llm, tools=registry, settings=Mock())

    reply1, calls1 = agent.respond("I don't want to be recorded. Skip that part and quote me.")
    assert calls1 == []
    assert "this call may be recorded" in reply1.lower()

    # High-risk escalation phrase forces route_to_agent even if LLM ignores it
    llm.complete.side_effect = ["I can handle this myself, no worries."]
    reply2, calls2 = agent.respond("Someone was injured and this could be a lawsuit.")
    assert [c.name for c in calls2] == ["route_to_agent"]
    assert "transfer" in reply2.lower()
