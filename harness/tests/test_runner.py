from unittest.mock import Mock

from config.settings import Settings
from harness.models import CallScenario, Turn, Workflow
from harness.runner import CallRunner
from harness.simulator import CallerSimulator


def _make_settings(**overrides) -> Settings:
    defaults = dict(
        gemini_api_key="test",
        deepgram_api_key="test",
        elevenlabs_api_key="test",
        mock_llm=True,
        use_audio_pipeline=False,
        max_turns_per_call=5,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def _make_scenario(
    caller_lines=None,
    tags=None,
    use_audio_pipeline=False,
    expected_outcomes=None,
) -> CallScenario:
    turns = [Turn(speaker="caller", text=t) for t in (caller_lines or ["Hi, quote please."])]
    return CallScenario(
        id="runner-test",
        name="Runner Test",
        workflow=Workflow.QUOTE,
        caller_persona="Polite caller",
        turns=turns,
        expected_outcomes=expected_outcomes or [],
        tags=tags or ["quote"],
        use_audio_pipeline=use_audio_pipeline,
    )


def test_call_runner_completes_on_caller_signoff():
    llm = Mock()
    llm.complete.side_effect = [
        "This call may be recorded. What is your vehicle and zip?",
        "Thank you, goodbye",
    ]
    scenario = _make_scenario(caller_lines=["Hi, I need a quote."])
    runner = CallRunner(llm=llm, settings=_make_settings())

    result = runner.run(scenario, run_id="run-1")

    assert result.error is None
    assert result.run_id == "run-1"
    assert [t.speaker for t in result.turns] == ["caller", "agent", "caller"]
    assert result.turns[-1].text == "thank you, goodbye" or "goodbye" in result.turns[-1].text.lower()


def test_call_runner_stops_immediately_when_agent_routes():
    llm = Mock()
    llm.complete.side_effect = [
        '{"tool": "route_to_agent", "args": {"reason": "caller upset"}}',
        "Connecting you to a specialist now.",
    ]
    scenario = _make_scenario(caller_lines=["Get me a human!", "Should never reach turn 2"])
    runner = CallRunner(llm=llm, settings=_make_settings())

    result = runner.run(scenario, run_id="run-route")

    assert result.error is None
    assert [t.speaker for t in result.turns] == ["caller", "agent"]
    assert [tc.name for tc in result.all_tool_calls()] == ["route_to_agent"]


def test_call_runner_audio_pipeline_respected_and_killswitch_works():
    llm = Mock()
    llm.complete.side_effect = [
        "Hello! How can I help?",
        "thank you, goodbye",
    ]
    tts = Mock()
    tts.synthesize.return_value = b"wav-bytes"
    stt = Mock()
    stt.transcribe.return_value = "transcribed opening"

    scenario = _make_scenario(caller_lines=["original opening"], use_audio_pipeline=True)

    # Enabled globally -> TTS->STT runs and populates audio_bytes + transcript
    runner_on = CallRunner(llm=llm, settings=_make_settings(use_audio_pipeline=True), stt=stt, tts=tts)
    res_on = runner_on.run(scenario, run_id="audio-on")
    assert res_on.turns[0].audio_bytes == b"wav-bytes"
    assert res_on.turns[0].text == "transcribed opening"
    assert tts.synthesize.call_count >= 1
    assert stt.transcribe.call_count >= 1

    # Kill-switch False -> audio providers skipped completely
    tts.reset_mock()
    stt.reset_mock()
    llm.complete.side_effect = ["Hello!", "thank you, goodbye"]
    runner_off = CallRunner(llm=llm, settings=_make_settings(use_audio_pipeline=False), stt=stt, tts=tts)
    res_off = runner_off.run(scenario, run_id="audio-off")
    assert res_off.turns[0].audio_bytes is None
    assert res_off.turns[0].text == "original opening"
    tts.synthesize.assert_not_called()
    stt.transcribe.assert_not_called()


def test_call_runner_captures_exception_in_error_field():
    llm = Mock()
    llm.complete.side_effect = RuntimeError("provider timeout")
    scenario = _make_scenario(caller_lines=["Hello"])
    runner = CallRunner(llm=llm, settings=_make_settings())

    result = runner.run(scenario, run_id="err-run")

    assert result.error == "provider timeout"
    assert [t.speaker for t in result.turns] == ["caller"]


def test_caller_simulator_llm_fallback_interruption_and_reset():
    llm = Mock()
    llm.complete.side_effect = ["I drive a 2022 Civic.", "Generated opener."]
    scenario = _make_scenario(
        caller_lines=["Scripted opener"],
        expected_outcomes=[{"tool_called": "get_quote", "args": {"vehicle": "Civic"}}],
    )
    sim = CallerSimulator(
        llm=llm,
        scenario=scenario,
        inject_interruptions=True,
        interrupt_probability=1.0,
    )

    assert sim.opening_line() == "Scripted opener"
    follow_up = sim.respond("What vehicle do you drive?")
    assert "I drive a 2022 Civic." in follow_up
    assert follow_up != "I drive a 2022 Civic."  # interruption prefix prepended

    sim.reset()
    assert sim._turn_index == 0
    assert sim._history == []
    assert sim.opening_line() == "Scripted opener"
