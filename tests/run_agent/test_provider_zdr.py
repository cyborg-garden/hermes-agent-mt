"""provider_routing.zdr reaches OpenRouter as provider.zdr on every agent path."""

import re
from pathlib import Path

import pytest

from tests.run_agent.test_provider_parity import _make_agent

ROOT = Path(__file__).resolve().parents[2]


def _provider(agent):
    kwargs = agent._build_api_kwargs([{"role": "user", "content": "hi"}])
    return (kwargs.get("extra_body") or {}).get("provider") or {}


def test_zdr_true_is_sent(monkeypatch):
    agent = _make_agent(monkeypatch, "openrouter")
    agent.provider_zdr = True
    assert _provider(agent)["zdr"] is True


@pytest.mark.parametrize("value", [None, False, "", 0])
def test_zdr_unset_or_off_sends_nothing(monkeypatch, value):
    agent = _make_agent(monkeypatch, "openrouter")
    agent.provider_zdr = value
    assert "zdr" not in _provider(agent)


def test_zdr_combines_with_ignore(monkeypatch):
    agent = _make_agent(monkeypatch, "openrouter")
    agent.provider_zdr = True
    agent.providers_ignored = ["relace"]
    prov = _provider(agent)
    assert prov["zdr"] is True and prov["ignore"] == ["relace"]


def test_zdr_not_sent_off_openrouter(monkeypatch):
    agent = _make_agent(monkeypatch, "openai-codex", api_mode="codex_responses",
                        base_url="https://chatgpt.com/backend-api/codex")
    agent.provider_zdr = True
    kwargs = agent._build_api_kwargs([{"role": "user", "content": "hi"}])
    assert "extra_body" not in kwargs


# Every place that builds an agent from provider_routing must carry zdr too.
# A path that forwards the ignore list but drops zdr silently loses the
# retention guarantee for that path (cron and delegated runs are the easy
# ones to miss).
_CALL_SITES = [
    "gateway/run.py",
    "cron/scheduler.py",
    "tui_gateway/server.py",
    "tools/delegate_tool.py",
    "hermes_cli/cli_agent_setup_mixin.py",
    "hermes_cli/cli_commands_mixin.py",
    "run_agent.py",
]


@pytest.mark.parametrize("rel", _CALL_SITES)
def test_every_routing_call_site_forwards_zdr(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    ignores = len(re.findall(r"^\s*providers_ignored=", text, re.MULTILINE))
    zdrs = len(re.findall(r"^\s*provider_zdr=", text, re.MULTILINE))
    assert ignores > 0, f"{rel}: expected a providers_ignored= call site"
    assert zdrs == ignores, f"{rel}: {ignores} routing call sites, {zdrs} forward provider_zdr"


def test_delegated_child_keeps_zdr_when_provider_is_overridden():
    text = (ROOT / "tools/delegate_tool.py").read_text(encoding="utf-8")
    assert "provider_zdr=child_provider_zdr" in text
    assert text.count("child_provider_zdr") == 2, "set once, forwarded once, never cleared"


# ── Config floor: holds however the agent was built ──────────────────────────

def _set_config(monkeypatch, routing):
    import hermes_cli.config as cfg
    monkeypatch.setattr(cfg, "read_raw_config", lambda: {"provider_routing": routing})


def test_config_floor_applies_without_the_kwarg(monkeypatch):
    """Background, API-server and one-shot agents never receive provider_zdr."""
    _set_config(monkeypatch, {"zdr": True})
    agent = _make_agent(monkeypatch, "openrouter")
    assert agent.provider_zdr is False
    assert _provider(agent)["zdr"] is True


def test_config_floor_off_sends_nothing(monkeypatch):
    _set_config(monkeypatch, {"ignore": ["relace"]})
    agent = _make_agent(monkeypatch, "openrouter")
    assert "zdr" not in _provider(agent)


def test_floor_survives_extra_body_override(monkeypatch):
    """A per-turn override that replaces `provider` must not drop the floor."""
    _set_config(monkeypatch, {"zdr": True})
    agent = _make_agent(monkeypatch, "openrouter")
    agent.request_overrides = {"extra_body": {"provider": {"sort": "price"}}}
    prov = _provider(agent)
    assert prov["zdr"] is True and prov["sort"] == "price"


def test_kwarg_survives_extra_body_override(monkeypatch):
    agent = _make_agent(monkeypatch, "openrouter")
    agent.provider_zdr = True
    agent.request_overrides = {"extra_body": {"provider": {"sort": "price"}}}
    assert _provider(agent)["zdr"] is True


@pytest.mark.parametrize("value,expected", [
    (True, True), ("true", True), ("yes", True), ("on", True), (1, True), ("1", True),
    ("${ZDR}", True), ("tru", True),
    (False, False), ("false", False), ("no", False), ("off", False), (0, False),
    ("", False), (None, False),
])
def test_coerce_zdr(value, expected):
    from agent.openrouter_zdr import coerce_zdr
    assert coerce_zdr(value) is expected


def test_auxiliary_calls_get_the_floor(monkeypatch):
    _set_config(monkeypatch, {"zdr": True})
    from agent.auxiliary_client import _build_call_kwargs
    kwargs = _build_call_kwargs(
        "openrouter", "some/model", [{"role": "user", "content": "hi"}],
        base_url="https://openrouter.ai/api/v1",
    )
    assert kwargs["extra_body"]["provider"]["zdr"] is True


def test_auxiliary_keeps_configured_provider_object(monkeypatch):
    _set_config(monkeypatch, {"zdr": True})
    from agent.auxiliary_client import _build_call_kwargs
    kwargs = _build_call_kwargs(
        "openrouter", "some/model", [{"role": "user", "content": "hi"}],
        extra_body={"provider": {"only": ["parasail"]}},
        base_url="https://openrouter.ai/api/v1",
    )
    assert kwargs["extra_body"]["provider"] == {"only": ["parasail"], "zdr": True}


def test_auxiliary_off_openrouter_untouched(monkeypatch):
    _set_config(monkeypatch, {"zdr": True})
    from agent.auxiliary_client import _build_call_kwargs
    kwargs = _build_call_kwargs(
        "custom", "some/model", [{"role": "user", "content": "hi"}],
        base_url="https://example.invalid/v1",
    )
    assert "provider" not in (kwargs.get("extra_body") or {})


def test_auxiliary_floor_off_by_default(monkeypatch):
    _set_config(monkeypatch, {})
    from agent.auxiliary_client import _build_call_kwargs
    kwargs = _build_call_kwargs(
        "openrouter", "some/model", [{"role": "user", "content": "hi"}],
        base_url="https://openrouter.ai/api/v1",
    )
    assert "provider" not in (kwargs.get("extra_body") or {})
