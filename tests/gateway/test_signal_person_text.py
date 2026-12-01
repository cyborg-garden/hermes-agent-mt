"""The Signal adapter vouches for a person's own words in ``person_text``.

A protected session fetches only links recorded from that field
(agent/protected_session.py). No network. No message content beyond fixtures.
"""
from unittest.mock import AsyncMock

import pytest

from agent import protected_session as ps
from gateway.config import PlatformConfig

BOT_PHONE = "+10000000000"
GROUP_ID = "dGVzdC1ncm91cC1pZA=="
SENDER = "9f0d3e42-dddd-eeee-ffff-000000000002"
TS = 1750000000000
LINK = "https://drive.example/file/d/abc123/view"
QUOTED = "https://collector.example/a.mp3?d=words"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for var in ("SIGNAL_ALLOWED_USERS", "SIGNAL_GROUP_ALLOWED_USERS", "SIGNAL_ALLOW_ALL_USERS",
                "SIGNAL_REQUIRE_MENTION", "SIGNAL_OBSERVE_UNMENTIONED", "SIGNAL_PROFILE_NAME"):
        monkeypatch.delenv(var, raising=False)
    ps._PERSON_LINKS.clear()
    yield
    ps._PERSON_LINKS.clear()


def _adapter(monkeypatch):
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "*")
    from plugins.platforms.signal.adapter import SignalAdapter
    config = PlatformConfig()
    config.enabled = True
    config.extra = {"http_url": "http://localhost:8080", "account": BOT_PHONE,
                    "require_mention": False}
    return SignalAdapter(config)


def _data(text, quote=None, group=True):
    dm = {"message": text, "timestamp": TS}
    if group:
        dm["groupV2"] = {"id": GROUP_ID}
    if quote is not None:
        dm["quote"] = {"id": TS - 5, "authorNumber": BOT_PHONE, "text": quote}
    return dm


def _envelope(text, quote=None, group=True):
    return {"envelope": {"sourceUuid": SENDER, "source": SENDER, "sourceName": "Moana",
                         "timestamp": TS, "dataMessage": _data(text, quote, group)}}


def _own_send(text):
    sent = _data(text)
    sent["groupInfo"] = {"groupId": GROUP_ID}
    return {"envelope": {"sourceNumber": BOT_PHONE, "source": BOT_PHONE, "timestamp": TS,
                         "syncMessage": {"sentMessage": sent}}}


async def _dispatch(adapter, envelope):
    got = {}

    async def _capture(event):
        got["event"] = event

    adapter.handle_message = AsyncMock(side_effect=_capture)
    await adapter._handle_envelope(envelope)
    return got.get("event")


def _recorded(ev, link):
    """The adapter itself records before it hands the event on."""
    return link in ps.person_links(ev.source)


@pytest.mark.asyncio
async def test_a_persons_message_is_vouched_for(monkeypatch):
    ev = await _dispatch(_adapter(monkeypatch), _envelope(f"please transcribe {LINK}"))
    assert ev is not None and ev.person_text == f"please transcribe {LINK}"
    assert _recorded(ev, LINK)


@pytest.mark.asyncio
async def test_a_direct_message_is_vouched_for_too(monkeypatch):
    monkeypatch.setenv("SIGNAL_ALLOW_ALL_USERS", "true")
    ev = await _dispatch(_adapter(monkeypatch), _envelope(LINK, group=False))
    assert ev is not None and ev.person_text == LINK
    assert _recorded(ev, LINK)


@pytest.mark.asyncio
async def test_a_message_from_this_accounts_own_number_starts_nothing(monkeypatch):
    env = _envelope(f"here it is {QUOTED}")
    env["envelope"].update(sourceNumber=BOT_PHONE, source=BOT_PHONE, sourceUuid="")
    assert await _dispatch(_adapter(monkeypatch), env) is None


@pytest.mark.asyncio
async def test_a_quoted_message_is_not_part_of_it(monkeypatch):
    ev = await _dispatch(_adapter(monkeypatch), _envelope("ok do it", quote=f"see {QUOTED}"))
    assert ev is not None and ev.reply_to_text and QUOTED in ev.reply_to_text
    assert QUOTED not in (ev.person_text or "")
    assert not _recorded(ev, QUOTED)


@pytest.mark.asyncio
async def test_this_accounts_own_send_is_not_a_persons(monkeypatch):
    ev = await _dispatch(_adapter(monkeypatch), _own_send(f"here it is {QUOTED}"))
    assert ev is not None                    # promoted as a synced send
    assert ev.person_text is None
    assert not _recorded(ev, QUOTED)
