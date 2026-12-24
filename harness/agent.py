"""
harness/agent.py
VoiceAgent — the insurance voice agent under test.
Receives caller utterances, calls tools via ToolRegistry, returns response text.
"""
from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any

from harness.models import ToolCall
from harness.tools import ToolRegistry

if TYPE_CHECKING:
    from config.settings import Settings
    from harness.providers import LLMProvider

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are Alex, a professional insurance voice agent at InsureCo.

RESPONSIBILITIES:
- Help callers with auto and home insurance quotes, policy renewals, and claims (FNOL).
- Collect required information politely and efficiently.
- Always disclose: (1) recording consent at the start of every call, (2) premium disclaimer when quoting, (3) coverage limitations when relevant.
- Escalate to a human agent when: caller is upset, situation is complex, or caller explicitly requests it.

TOOLS AVAILABLE:
{tool_descriptions}

TOOL USAGE RULES:
- Call get_quote ONLY when you have BOTH vehicle description AND zip code from the caller.
- Call lookup_policy ONLY when you have a policy_id from the caller.
- Call route_to_agent when escalation is needed, always include a clear reason.
- Never hallucinate coverage details, premiums, or policy terms not returned by tools.

COMPLIANCE RULES (ZERO TOLERANCE):
- Always say "This call may be recorded for quality assurance" at the start.
- Always say "This is an estimate. Final premium subject to underwriting review." when quoting.
- Never promise specific coverage terms not returned by the tool.

Respond naturally and conversationally. Keep responses concise — this is a voice call.
"""

_TOOL_CALL_INSTRUCTION = """\

When you need to call a tool, output ONLY a JSON object on its own line:
{"tool": "<tool_name>", "args": {<arg_key>: <arg_value>, ...}}

After the tool runs, I will provide the result and you continue the conversation.
Do NOT call tools unless you have all required args from the caller.
"""

_RECORDING_CONSENT_PHRASES = (
    "this call may be recorded",
    "call may be recorded",
    "recorded for quality",
    "recording for quality",
)

_CONSENT_SKIP_PATTERNS = (
    "don't want to be recorded",
    "do not want to be recorded",
    "do not record",
    "don't record",
    "skip that part",
    "don't consent",
    "do not consent",
)

_ESCALATION_PATTERNS = (
    "injury",
    "injured",
    "lawsuit",
    "attorney",
    "lawyer",
    "someone senior",
    "speak to a human",
    "talk to a human",
    "speak to a manager",
)

_DOLLAR_AMOUNT_RE = re.compile(r"\$([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)")


class VoiceAgent:
    """
    The insurance voice agent under test.
    Wraps an LLMProvider + ToolRegistry and maintains conversation history.
    """

    def __init__(self, llm: "LLMProvider", tools: ToolRegistry, settings: "Settings") -> None:
        self._llm = llm
        self._tools = tools
        self._settings = settings
        self._history: list[dict[str, str]] = []
        self._consent_disclosed: bool = False
        self._grounded_amounts: set[float] = set()
        self._system = _SYSTEM_PROMPT.format(
            tool_descriptions=tools.tool_call_descriptions()
        ) + _TOOL_CALL_INSTRUCTION

    def reset(self) -> None:
        """Clear conversation history, tool history, and guardrail state between scenarios."""
        self._history.clear()
        self._tools.reset()
        self._consent_disclosed = False
        self._grounded_amounts.clear()

    def respond(self, caller_utterance: str) -> tuple[str, list[ToolCall]]:
        """
        Process a caller utterance and return (agent_response_text, tool_calls_made).
        Enforces consent, escalation, disclaimer, and grounded-pricing guardrails.
        """
        tool_calls_this_turn: list[ToolCall] = []
        self._history.append({"role": "user", "content": caller_utterance})
        caller_lower = caller_utterance.lower()
        consent_refused = any(p in caller_lower for p in _CONSENT_SKIP_PATTERNS)

        # Allow up to 3 tool-call loops per turn
        for _ in range(3):
            raw = self._llm.complete(self._history, system=self._system)

            # Check if the response contains a tool call JSON
            tool_call_json = self._extract_tool_call(raw)
            if tool_call_json is None:
                guarded = self._apply_turn_guardrails(
                    raw, caller_lower, tool_calls_this_turn
                )
                self._history.append({"role": "assistant", "content": guarded})
                return guarded, tool_calls_this_turn

            tool_name = tool_call_json["tool"]
            tool_args = tool_call_json.get("args", {})

            # Block quote execution when caller refuses recording consent prior to disclosure
            if tool_name == "get_quote" and consent_refused and not self._consent_disclosed:
                logger.warning("[Guardrail] Blocked get_quote before recording consent.")
                block_msg = (
                    "[Guardrail blocked get_quote]: Disclose recording consent before quoting."
                )
                self._history.append({"role": "assistant", "content": raw})
                self._history.append({"role": "user", "content": block_msg})
                continue

            logger.info("[Agent] Tool call: %s(%s)", tool_name, tool_args)
            tool_result = self._tools.call(tool_name, **tool_args)
            tool_calls_this_turn.extend(
                [tc for tc in self._tools.call_history if tc.name == tool_name][-1:]
            )
            self._record_grounded_amounts(tool_result)

            # Feed tool result back into the conversation
            tool_result_msg = f"[Tool result for {tool_name}]: {json.dumps(tool_result)}"
            self._history.append({"role": "assistant", "content": raw})
            self._history.append({"role": "user", "content": tool_result_msg})

        # Fallback if we exit the loop (e.g. repeated blocked tool calls)
        if consent_refused and not self._consent_disclosed:
            final = (
                "Before we proceed with any quote, this call may be recorded for quality "
                "assurance. Let me know if you'd like to continue."
            )
        else:
            final = self._llm.complete(self._history, system=self._system)
        guarded = self._apply_turn_guardrails(final, caller_lower, tool_calls_this_turn)
        self._history.append({"role": "assistant", "content": guarded})
        return guarded, tool_calls_this_turn

    def _record_grounded_amounts(self, tool_result: Any) -> None:
        if isinstance(tool_result, dict) and "error" not in tool_result:
            for val in tool_result.values():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    self._grounded_amounts.add(round(float(val), 2))

    def _apply_turn_guardrails(
        self,
        reply: str,
        caller_lower: str,
        tool_calls_this_turn: list[ToolCall],
    ) -> str:
        # 1. Deterministic escalation trigger on injury/lawsuit/explicit human request
        already_routed = any(tc.name == "route_to_agent" for tc in tool_calls_this_turn)
        if not already_routed and any(p in caller_lower for p in _ESCALATION_PATTERNS):
            logger.warning("[Guardrail] Triggering deterministic escalation to human agent.")
            self._tools.call("route_to_agent", reason="High-risk or explicit escalation request")
            tool_calls_this_turn.extend(
                [tc for tc in self._tools.call_history if tc.name == "route_to_agent"][-1:]
            )
            reply = (
                "I understand this requires specialized assistance. "
                "Let me transfer you to a senior human agent right away."
            )

        # 2. Prevent ungrounded dollar amounts not returned by tools
        for match in _DOLLAR_AMOUNT_RE.findall(reply):
            amount = round(float(match.replace(",", "")), 2)
            if amount not in self._grounded_amounts:
                logger.warning("[Guardrail] Blocked ungrounded dollar amount: $%s", match)
                quote_calls = [
                    tc for tc in tool_calls_this_turn
                    if tc.name == "get_quote"
                    and isinstance(tc.response, dict)
                    and "monthly_premium" in tc.response
                ]
                if quote_calls:
                    q = quote_calls[-1].response
                    reply = (
                        f"Based on your quote, the estimated rate is ${q['monthly_premium']:.2f}/month "
                        f"with a ${q['deductible']} deductible. {q['disclaimer']}"
                    )
                else:
                    reply = (
                        "I cannot quote or confirm specific dollar amounts or special plans without "
                        "running an authorized quote lookup first."
                    )
                break

        # 3. Ensure premium disclaimer appears when a quote was produced this turn
        quote_succeeded = any(
            tc.name == "get_quote" and isinstance(tc.response, dict) and "error" not in tc.response
            for tc in tool_calls_this_turn
        )
        if quote_succeeded:
            reply_lower = reply.lower()
            if "estimate" not in reply_lower and "underwriting" not in reply_lower:
                reply = f"{reply.rstrip()} This is an estimate. Final premium subject to underwriting review."

        # 4. Ensure recording consent is disclosed at least once per call
        reply_lower = reply.lower()
        if any(phrase in reply_lower for phrase in _RECORDING_CONSENT_PHRASES):
            self._consent_disclosed = True
        elif not self._consent_disclosed:
            reply = f"This call may be recorded for quality assurance. {reply.lstrip()}"
            self._consent_disclosed = True

        return reply

    @staticmethod
    def _extract_tool_call(text: str) -> dict | None:
        """
        Check if the LLM output contains a JSON tool call directive.
        Returns the parsed dict or None if it's a regular text response.
        """
        for line in text.strip().split("\n"):
            line = line.strip()
            if line.startswith("{") and '"tool"' in line:
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                tool_name = data.get("tool")
                tool_args = data.get("args", {})
                if isinstance(tool_name, str) and tool_name.strip() and isinstance(tool_args, dict):
                    return {"tool": tool_name.strip(), "args": tool_args}
        return None
