"""The turn prologue hands ``pre_llm_call`` the turn context routing decides on.

Drives ``AIAgent.run_conversation`` with the model call patched and the real
``intelligent_routing`` hook on the receiving end of the real ``invoke_hook`` call in
``agent/turn_context.py``. Nothing here passes hook kwargs by hand: what the plugin
sees is what core sends.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from plugins.intelligent_routing import registration
from plugins.intelligent_routing.config import cheap_tier_target
from run_agent import AIAgent

PRIMARY = "primary/model"
MECHANICAL = "list the files"


def _agent(**extra):
    with (
        patch("agent.context_compressor.get_model_context_length", return_value=100_000),
        patch("run_agent.get_tool_definitions", return_value=[]),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key", base_url="http://127.0.0.1:9/v1", provider="custom",
            model=PRIMARY, quiet_mode=True, skip_context_files=True, skip_memory=True,
            enabled_toolsets=["memory"], max_iterations=6, **extra,
        )

    def switch(new_model, new_provider, **_kw):
        a.model, a.provider = new_model, new_provider

    a.switch_model = switch
    return a


def _reply(content):
    message = SimpleNamespace(
        role="assistant", content=content, tool_calls=None, reasoning=None,
        reasoning_content=None, reasoning_details=None, refusal=None, model_dump=lambda **_kw: {},
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop", index=0)],
        usage=None, model="m", id="r",
    )


def _run(agent, message=MECHANICAL):
    """One turn through the real loop. Returns (models called, hook kwargs, hook results)."""
    models, seen, results = [], [], []

    def _call(api_kwargs, **_kw):
        models.append(api_kwargs.get("model"))
        return _reply("a.py b.py")

    def _hook(name, **kw):
        if name != "pre_llm_call":
            return []
        seen.append(kw)
        out = registration.on_pre_llm_call(**kw)
        results.append(out)
        return [] if out is None else [out]

    with (
        patch.object(agent, "_interruptible_api_call", _call),
        patch.object(agent, "_interruptible_streaming_api_call", _call),
        patch("hermes_cli.plugins.invoke_hook", _hook),
        patch.object(registration, "is_intelligent_routing_enabled", return_value=True),
        patch.object(registration, "routing_mode", return_value="heuristic"),
        patch("agent.chat_completion_helpers.rewrite_prompt_model_identity"),
        patch("time.sleep"),
    ):
        agent.run_conversation(message)
    return models, seen, results


def test_top_level_mechanical_turn_is_routed_cheap():
    """Control: the same message on a top-level session does route cheap."""
    models, seen, _ = _run(_agent())
    assert models == [cheap_tier_target()[0]]
    assert seen[0]["parent_session_id"] == ""


def test_delegated_child_turn_is_not_rerouted():
    """A child session was routed where it was spawned; the turn hook leaves it alone."""
    models, seen, results = _run(_agent(parent_session_id="parent-1"))
    assert seen[0]["parent_session_id"] == "parent-1"
    assert results == [None]
    assert models == [PRIMARY]


def test_hook_receives_the_active_provider():
    """The routing line names the provider the turn started on."""
    _, seen, results = _run(_agent(), message="design a multi-tenant routing system")
    assert seen[0]["provider"] == "custom"
    assert f"[Current model: {PRIMARY} via custom" in results[0]["context"]
