"""discord.reply_counts_as_mention: what the intake filters still refuse.

A person's reply to one of this bot's messages passes the require-mention
gate (see the ``reply_counts_as_mention`` tests in
``test_discord_free_response.py``). The rule stands in for the @mention and
nothing else, so every filter that runs before that gate keeps its verdict:
bot admission, the user allowlist, and the "another bot is addressed and we
are not" rule.

These tests drive the REAL ``on_message`` closure registered by ``connect()``.
"""

import os
from types import SimpleNamespace

import pytest

from gateway.config import load_gateway_config

import plugins.platforms.discord.adapter as discord_platform
from tests.gateway.test_discord_bot_role_gate import (
    _connected_adapter,
    _guild,
    _ids,
    _member,
)

HUMAN_ID = 1001
OTHER_HUMAN_ID = 1002
OTHER_BOT_ID = 2001
THIRD_BOT_ID = 2002

_ENV_VARS = (
    "DISCORD_ALLOW_BOTS",
    "DISCORD_ALLOWED_USERS",
    "DISCORD_ALLOWED_ROLES",
    "DISCORD_ALLOWED_BOT_ROLES",
    "DISCORD_ALLOWED_BOT_USERS",
    "DISCORD_ALLOW_ALL_USERS",
    "DISCORD_ALLOWED_CHANNELS",
    "DISCORD_IGNORED_CHANNELS",
    "DISCORD_FREE_RESPONSE_CHANNELS",
    "DISCORD_CHANNEL_SCOPED_ACCESS",
    "DISCORD_BOTS_REQUIRE_INLINE_MENTION",
    "DISCORD_REQUIRE_MENTION",
    "DISCORD_THREAD_REQUIRE_MENTION",
    "DISCORD_REPLY_COUNTS_AS_MENTION",
    "DISCORD_IGNORE_NO_MENTION",
    "GATEWAY_ALLOW_ALL_USERS",
    "GATEWAY_ALLOWED_USERS",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _reply_to_self(author, client_user, *, mentions=(), content="and another thing"):
    """A reply to one of our messages. ``mentions`` is empty when the ping is off."""
    guild = _guild()
    return SimpleNamespace(
        id=next(_ids),
        author=author,
        type=discord_platform.discord.MessageType.reply,
        channel=SimpleNamespace(id=222, name="general", guild=guild, parent_id=None),
        guild=guild,
        content=content,
        mentions=list(mentions),
        role_mentions=[],
        attachments=[],
        reference=SimpleNamespace(
            message_id=555,
            resolved=SimpleNamespace(id=555, author=client_user, content="earlier", attachments=[]),
            cached_message=None,
        ),
    )


async def _reaches_mention_gate(monkeypatch, build):
    """True when on_message hands the message on to ``_handle_message``."""
    adapter, bot, handle = await _connected_adapter(monkeypatch)
    try:
        message = build(adapter, bot)
        await bot._events["on_message"](message)
        return handle.await_count == 1
    finally:
        await adapter.disconnect()


@pytest.mark.asyncio
async def test_allowed_human_reply_reaches_the_mention_gate(monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", str(HUMAN_ID))

    def build(adapter, bot):
        message = _reply_to_self(_member(HUMAN_ID, bot=False), bot.user)
        assert adapter._is_human_reply_to_self(message) is True
        return message

    assert await _reaches_mention_gate(monkeypatch, build) is True


@pytest.mark.asyncio
async def test_reply_from_a_user_off_the_allowlist_is_still_dropped(monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", str(HUMAN_ID))

    def build(adapter, bot):
        return _reply_to_self(_member(OTHER_HUMAN_ID, bot=False), bot.user)

    assert await _reaches_mention_gate(monkeypatch, build) is False


@pytest.mark.asyncio
async def test_human_reply_that_mentions_another_bot_is_not_for_us(monkeypatch):
    """The multi-agent rule wins: another bot is addressed and we are not."""
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", str(HUMAN_ID))

    def build(adapter, bot):
        other_bot = _member(OTHER_BOT_ID, bot=True)
        return _reply_to_self(
            _member(HUMAN_ID, bot=False),
            bot.user,
            mentions=[other_bot],
            content=f"<@{OTHER_BOT_ID}> what do you think",
        )

    assert await _reaches_mention_gate(monkeypatch, build) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_bots", ["none", "mentions"])
async def test_bot_reply_with_ping_off_is_still_dropped(monkeypatch, allow_bots):
    """A bot's reply to us is not a mention, so bot admission is unchanged."""
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", allow_bots)

    def build(adapter, bot):
        message = _reply_to_self(_member(OTHER_BOT_ID, bot=True), bot.user)
        assert adapter._is_human_reply_to_self(message) is False
        return message

    assert await _reaches_mention_gate(monkeypatch, build) is False


@pytest.mark.asyncio
async def test_bot_reply_ping_still_needs_the_inline_mention(monkeypatch):
    """bots_require_inline_mention keeps refusing a reply chip from a bot."""
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "mentions")
    monkeypatch.setenv("DISCORD_BOTS_REQUIRE_INLINE_MENTION", "true")

    def build(adapter, bot):
        # Reply ping on: Discord adds us to ``mentions`` with no inline token.
        return _reply_to_self(_member(OTHER_BOT_ID, bot=True), bot.user, mentions=[bot.user])

    assert await _reaches_mention_gate(monkeypatch, build) is False


@pytest.mark.asyncio
async def test_bot_reply_that_mentions_a_third_bot_is_not_for_us(monkeypatch):
    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "all")

    def build(adapter, bot):
        third = _member(THIRD_BOT_ID, bot=True)
        return _reply_to_self(
            _member(OTHER_BOT_ID, bot=True),
            bot.user,
            mentions=[third],
            content=f"<@{THIRD_BOT_ID}> over to you",
        )

    assert await _reaches_mention_gate(monkeypatch, build) is False


# ---------------------------------------------------------------------------
# config.yaml bridge: discord.reply_counts_as_mention reaches the env var
# ---------------------------------------------------------------------------


def _write_config(tmp_path, monkeypatch, body):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(body, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))


def test_bridges_reply_counts_as_mention_from_config_yaml(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, "discord:\n  reply_counts_as_mention: false\n")

    load_gateway_config()

    assert os.environ.get("DISCORD_REPLY_COUNTS_AS_MENTION") == "false"


def test_reply_counts_as_mention_yaml_does_not_overwrite_env(tmp_path, monkeypatch):
    """A ``.env`` value wins over config.yaml (#109032)."""
    from hermes_cli import env_loader
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", {"DISCORD_REPLY_COUNTS_AS_MENTION"})
    _write_config(tmp_path, monkeypatch, "discord:\n  reply_counts_as_mention: false\n")
    monkeypatch.setenv("DISCORD_REPLY_COUNTS_AS_MENTION", "true")

    load_gateway_config()

    assert os.environ.get("DISCORD_REPLY_COUNTS_AS_MENTION") == "true"
