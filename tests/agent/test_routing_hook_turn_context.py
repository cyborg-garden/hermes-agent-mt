"""The turn prologue hands ``pre_llm_call`` the turn context routing decides on.

Calls the real ``_collect_pre_llm_call_context`` with the real ``intelligent_routing``
hook on the receiving end of ``invoke_hook``. Nothing here passes hook kwargs by hand:
what the plugin sees is what core sends.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from agent.turn_context import _collect_pre_llm_call_context
from plugins.intelligent_routing import registration

PRIMARY = "primary/model"


def _agent(parent_session_id=None):
    return SimpleNamespace(
        _persist_disabled=False, _parent_session_id=parent_session_id,
        _user_id=None, _user_id_alt=None, session_id="s-1",
        model=PRIMARY, provider="custom", platform="cli",
    )


def _run(agent, message):
    seen, results = [], []

    def _hook(name, **kw):
        if name != "pre_llm_call":
            return []
        seen.append(kw)
        out = registration.on_pre_llm_call(**kw)
        results.append(out)
        return [] if out is None else [out]

    with (
        patch("hermes_cli.lifecycle.invoke_hook", _hook),
        patch.object(registration, "is_intelligent_routing_enabled", return_value=True),
        patch.object(registration, "routing_mode", return_value="heuristic"),
    ):
        _collect_pre_llm_call_context(
            agent, effective_task_id="t-1", turn_id="turn-1", original_user_message=message,
            messages=[{"role": "user", "content": message}], conversation_history=None,
        )
    return seen, results


def test_top_level_turn_sends_empty_parent():
    seen, _ = _run(_agent(), "list the files")
    assert seen[0]["parent_session_id"] == ""


def test_delegated_child_turn_is_not_rerouted():
    """A child session was routed where it was spawned; the turn hook leaves it alone."""
    seen, results = _run(_agent(parent_session_id="parent-1"), "list the files")
    assert seen[0]["parent_session_id"] == "parent-1"
    assert results == [None]


def test_hook_receives_the_active_provider():
    """The routing line names the provider the turn started on."""
    seen, results = _run(_agent(), "design a multi-tenant routing system")
    assert seen[0]["provider"] == "custom"
    assert f"[Current model: {PRIMARY} via custom" in results[0]["context"]
