import pytest
from unittest import mock
from harness.tools import ToolRegistry, _REGISTRY, get_quote, _QUOTE_FIXTURES, route_to_agent, _ROUTING_LOG
from harness.models import ToolCall

def test_tool_registry_unknown_tool():
    """Test that ToolRegistry handles unknown tool calls correctly."""
    registry = ToolRegistry()

    # Call with an unknown tool name
    result = registry.call("some_unknown_tool_name", param1="value1", param2=123)

    # Assert return value is None
    assert result is None

    # Assert call_history recorded the tool call correctly
    assert len(registry.call_history) == 1

    call_record = registry.call_history[0]
    assert call_record.name == "some_unknown_tool_name"
    assert call_record.args == {"param1": "value1", "param2": 123}
    assert call_record.response is None

def test_tool_registry_execution():
    """Test that ToolRegistry successfully executes a tool and records it."""

    def mock_fn(**kwargs):
        return {"status": "success", "data": kwargs}

    with mock.patch.dict("harness.tools._REGISTRY", {"mock_tool": (mock_fn, [])}):
        registry = ToolRegistry()
        result = registry.call("mock_tool", arg1="test", arg2=42)

        assert result == {"status": "success", "data": {"arg1": "test", "arg2": 42}}
        assert len(registry.call_history) == 1

        call_record = registry.call_history[0]
        assert call_record.name == "mock_tool"
        assert call_record.args == {"arg1": "test", "arg2": 42}
        assert call_record.response == {"status": "success", "data": {"arg1": "test", "arg2": 42}}

def test_tool_registry_error_handling():
    """Test that ToolRegistry handles ValueErrors raised by tools."""

    def mock_fn_error(**kwargs):
        raise ValueError("Missing required arguments")

    with mock.patch.dict("harness.tools._REGISTRY", {"mock_error_tool": (mock_fn_error, [])}):
        registry = ToolRegistry()
        result = registry.call("mock_error_tool", arg1="test")

        assert result == {"error": "Missing required arguments"}
        assert len(registry.call_history) == 1

        call_record = registry.call_history[0]
        assert call_record.name == "mock_error_tool"
        assert call_record.args == {"arg1": "test"}
        assert call_record.response == {"error": "Missing required arguments"}

def test_get_quote_success():
    """Test get_quote with valid vehicle and zip_code."""
    vehicle = "2020 Honda Civic"
    zip_code = "12345"

    quote = get_quote(vehicle, zip_code)

    # Verify the returned quote matches the default fixture but with updated vehicle and zip_code
    assert quote["vehicle"] == vehicle
    assert quote["zip_code"] == zip_code

    # Verify other fields from default fixture
    default_fixture = _QUOTE_FIXTURES["default"]
    assert quote["monthly_premium"] == default_fixture["monthly_premium"]
    assert quote["annual_premium"] == default_fixture["annual_premium"]
    assert quote["coverage"] == default_fixture["coverage"]
    assert quote["deductible"] == default_fixture["deductible"]
    assert quote["disclaimer"] == default_fixture["disclaimer"]

def test_get_quote_missing_vehicle():
    """Test get_quote raises ValueError when vehicle is empty string."""
    with pytest.raises(ValueError, match="get_quote requires both 'vehicle' and 'zip_code' args."):
        get_quote("", "12345")

def test_get_quote_missing_zip_code():
    """Test get_quote raises ValueError when zip_code is empty string."""
    with pytest.raises(ValueError, match="get_quote requires both 'vehicle' and 'zip_code' args."):
        get_quote("2020 Honda Civic", "")

def test_get_quote_none_vehicle():
    """Test get_quote raises ValueError when vehicle is None."""
    with pytest.raises(ValueError, match="get_quote requires both 'vehicle' and 'zip_code' args."):
        get_quote(None, "12345") # type: ignore

def test_get_quote_none_zip_code():
    """Test get_quote raises ValueError when zip_code is None."""
    with pytest.raises(ValueError, match="get_quote requires both 'vehicle' and 'zip_code' args."):
        get_quote("2020 Honda Civic", None) # type: ignore

def test_route_to_agent_success():
    """Test that route_to_agent returns correct entry and appends to _ROUTING_LOG."""
    initial_len = len(_ROUTING_LOG)
    reason = "complex claim"

    result = route_to_agent(reason)

    assert result == {"reason": reason, "status": "routed"}
    assert len(_ROUTING_LOG) == initial_len + 1
    assert _ROUTING_LOG[-1] == result

def test_route_to_agent_empty_reason():
    """Test that route_to_agent raises ValueError when reason is empty."""
    with pytest.raises(ValueError, match="route_to_agent requires 'reason' arg."):
        route_to_agent("")

def test_route_to_agent_none_reason():
    """Test that route_to_agent raises ValueError when reason is None."""
    with pytest.raises(ValueError, match="route_to_agent requires 'reason' arg."):
        route_to_agent(None)

@pytest.fixture(autouse=True)
def clear_routing_log():
    """Clear the _ROUTING_LOG before and after each test."""
    _ROUTING_LOG.clear()
    yield
    _ROUTING_LOG.clear()
