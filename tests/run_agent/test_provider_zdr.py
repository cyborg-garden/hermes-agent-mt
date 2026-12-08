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
    block = text.split("if override_provider:", 1)[1].split("child_max_tokens", 1)[0]
    assert "child_provider_zdr" not in block, "an override must not clear zdr"
