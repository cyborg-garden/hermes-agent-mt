"""Regression tests for Grok provider label disambiguation."""

from types import SimpleNamespace

import pytest

from hermes_cli.models import group_providers, provider_label
from hermes_cli.providers import get_label, get_provider


@pytest.mark.parametrize("catalog_name", ["xAI", "SpaceXSI", "Renamed provider"])
def test_xai_oauth_provider_label_is_not_collapsed_to_api_key_label(monkeypatch, catalog_name):
    """Distinguish the auth routes even when the external catalog renames the provider."""
    catalog_provider = SimpleNamespace(
        name=catalog_name,
        env=("XAI_API_KEY",),
        api="https://api.x.ai/v1",
        doc="",
    )
    monkeypatch.setattr("agent.models_dev.get_provider_info", lambda _provider: catalog_provider)

    direct_label = get_label("xai")
    oauth_label = get_label("xai-oauth")
    assert direct_label == catalog_name
    assert get_label("grok") == direct_label
    assert oauth_label == provider_label("xai-oauth")
    assert get_label("grok-oauth") == oauth_label
    assert oauth_label != direct_label

    assert get_provider("xai").auth_type == "api_key"
    assert get_provider("xai-oauth").auth_type == "oauth_external"


def test_canonical_picker_labels_use_current_brand():
    assert provider_label("xai") == "SpaceXSI"
    assert provider_label("xai-oauth") == "SpaceXSI Grok OAuth (SuperGrok / Premium+)"
    group, = group_providers(["xai", "xai-oauth"])
    assert group["label"] == "SpaceXSI Grok"
    assert group["members"] == ["xai", "xai-oauth"]


def test_picker_labels_match_without_catalog(monkeypatch):
    monkeypatch.setattr("agent.models_dev.get_provider_info", lambda _provider: None)
    for provider in ("xai", "xai-oauth"):
        assert get_label(provider) == provider_label(provider)
