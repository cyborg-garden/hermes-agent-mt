"""The Signal adapter passes the disappearing-message timer on to plugins.

signal-cli puts ``expiresInSeconds`` on every dataMessage. The adapter carries
it (and the attachment ids) in ``event.metadata["signal"]`` so a retention
plugin can match a chat's timer. The metadata holds no message content.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType

BOT_PHONE = "+10000000000"
GROUP_ID = "dGVzdC1ncm91cC1pZA=="
SENDER = "00000000-0000-0000-0000-000000000002"
TS = 1750000000000


@pytest.fixture(autouse=True)
def _isolate_signal_env(monkeypatch):
    for var in ("SIGNAL_ALLOWED_USERS", "SIGNAL_GROUP_ALLOWED_USERS", "SIGNAL_ALLOW_ALL_USERS",
                "SIGNAL_REQUIRE_MENTION", "SIGNAL_OBSERVE_UNMENTIONED", "SIGNAL_PROFILE_NAME"):
        monkeypatch.delenv(var, raising=False)


def _adapter(monkeypatch):
    monkeypatch.setenv("SIGNAL_GROUP_ALLOWED_USERS", "*")
    from plugins.platforms.signal.adapter import SignalAdapter
    config = PlatformConfig()
    config.enabled = True
    config.extra = {"http_url": "http://localhost:8080", "account": BOT_PHONE,
                    "require_mention": False}
    return SignalAdapter(config)


def _envelope(expires=None, group=True, text="hello there"):
    dm = {"message": text, "timestamp": TS}
    if group:
        dm["groupV2"] = {"id": GROUP_ID}
    if expires is not None:
        dm["expiresInSeconds"] = expires
    return {"envelope": {"sourceUuid": SENDER, "source": SENDER, "sourceName": "Test Sender",
                         "timestamp": TS, "dataMessage": dm}}


async def _dispatch(adapter, envelope):
    got = {}

    async def _capture(event):
        got["event"] = event

    adapter.handle_message = AsyncMock(side_effect=_capture)
    await adapter._handle_envelope(envelope)
    return got.get("event")


# ------------------------------------------------------------ timer on events

def test_adapter_parses_the_timer():
    from plugins.platforms.signal.adapter import parse_expires_in_seconds as p
    assert p(None) == 0
    assert p(0) == 0
    assert p(604800) == 604800
    assert p("3600") == 3600
    assert p(-1) is None
    assert p(True) is None
    assert p("soon") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("value,expected", [(604800, 604800), (30, 30), (0, 0), (None, 0)])
async def test_timer_reaches_the_event(monkeypatch, value, expected):
    ev = await _dispatch(_adapter(monkeypatch), _envelope(expires=value))
    assert ev is not None
    assert ev.metadata["signal"]["expires_in_seconds"] == expected
    assert ev.metadata["signal"]["timestamp_ms"] == TS


@pytest.mark.asyncio
async def test_dm_carries_the_timer_too(monkeypatch):
    ev = await _dispatch(_adapter(monkeypatch), _envelope(expires=3600, group=False))
    assert ev is not None and ev.metadata["signal"]["expires_in_seconds"] == 3600


@pytest.mark.asyncio
async def test_unreadable_timer_is_reported_as_unknown(monkeypatch):
    ev = await _dispatch(_adapter(monkeypatch), _envelope(expires="never"))
    assert ev is not None and ev.metadata["signal"]["expires_in_seconds"] is None


@pytest.mark.asyncio
async def test_timer_change_alone_does_not_start_a_turn(monkeypatch):
    env = _envelope(expires=3600, text="")
    env["envelope"]["dataMessage"]["isExpirationUpdate"] = True
    assert await _dispatch(_adapter(monkeypatch), env) is None


@pytest.mark.asyncio
async def test_metadata_holds_no_message_content(monkeypatch):
    ev = await _dispatch(_adapter(monkeypatch), _envelope(expires=60, text="a private sentence"))
    assert "private" not in repr(ev.metadata)


@pytest.mark.asyncio
async def test_attachment_ids_reach_the_event_even_when_not_fetched(monkeypatch):
    a = _adapter(monkeypatch)
    a.ignore_attachments = True
    env = _envelope(expires=300, text="see attached")
    env["envelope"]["dataMessage"]["attachments"] = [
        {"id": "fakeAttachment001", "contentType": "audio/aac", "size": 10}]
    ev = await _dispatch(a, env)
    assert ev is not None and ev.metadata["signal"]["attachment_ids"] == ["fakeAttachment001"]


# ------------------------------------------------------- retention listeners

@pytest.mark.asyncio
async def test_uncaptioned_attachment_it_could_not_fetch_is_still_reported(monkeypatch):
    import plugins.platforms.signal.adapter as sig
    heard = []
    monkeypatch.setattr(sig, "RETENTION_LISTENERS", [lambda c, s, m: heard.append((c, s, m))])
    a = _adapter(monkeypatch)
    a.ignore_attachments = True
    env = _envelope(expires=300, text="")
    env["envelope"]["dataMessage"]["attachments"] = [
        {"id": "fakeVideo001", "contentType": "video/mp4", "size": 10}]
    assert await _dispatch(a, env) is None              # no turn
    assert len(heard) == 1
    chat_id, sender, meta = heard[0]
    assert chat_id == f"group:{GROUP_ID}" and sender == SENDER
    assert meta == {"expires_in_seconds": 300, "timestamp_ms": TS, "attachment_ids": ["fakeVideo001"]}


@pytest.mark.asyncio
async def test_empty_envelope_without_attachments_notifies_nobody(monkeypatch):
    import plugins.platforms.signal.adapter as sig
    heard = []
    monkeypatch.setattr(sig, "RETENTION_LISTENERS", [lambda c, s, m: heard.append(m)])
    assert await _dispatch(_adapter(monkeypatch), _envelope(expires=300, text="")) is None
    assert heard == []


def test_a_failing_listener_does_not_stop_the_others(monkeypatch):
    import plugins.platforms.signal.adapter as sig
    heard = []

    def _boom(chat_id, sender, meta):
        raise RuntimeError("listener bug")

    monkeypatch.setattr(sig, "RETENTION_LISTENERS", [_boom, lambda c, s, m: heard.append(m)])
    sig._notify_retention("group:x", SENDER, {"attachment_ids": ["one"]})
    assert heard == [{"attachment_ids": ["one"]}]


# ------------------------------------------------- merged events keep a timer

def test_merged_queued_events_keep_the_shortest_timer():
    from gateway.platforms.event import _merge_retention_metadata
    queued = SimpleNamespace(metadata={"signal": {"expires_in_seconds": 0, "timestamp_ms": 1}})
    newer = SimpleNamespace(metadata={"signal": {"expires_in_seconds": 3600, "timestamp_ms": 2}})
    _merge_retention_metadata(queued, newer)
    assert queued.metadata["signal"]["expires_in_seconds"] == 3600
    assert queued.metadata["signal"]["timestamp_ms"] == 1
    a = SimpleNamespace(metadata={"signal": {"expires_in_seconds": 86400}})
    _merge_retention_metadata(a, SimpleNamespace(metadata={"signal": {"expires_in_seconds": 60}}))
    assert a.metadata["signal"]["expires_in_seconds"] == 60
    b = SimpleNamespace(metadata={"signal": {"expires_in_seconds": 0}})
    _merge_retention_metadata(b, SimpleNamespace(metadata={"signal": {"expires_in_seconds": None}}))
    assert b.metadata["signal"]["expires_in_seconds"] is None


def test_merged_events_keep_every_attachment_id():
    from gateway.platforms.event import _merge_retention_metadata
    a = SimpleNamespace(metadata={"signal": {"expires_in_seconds": 60, "attachment_ids": ["one"]}})
    _merge_retention_metadata(
        a, SimpleNamespace(metadata={"signal": {"expires_in_seconds": 60, "attachment_ids": ["two", "one"]}}))
    assert a.metadata["signal"]["attachment_ids"] == ["one", "two"]


def test_merge_leaves_events_without_a_timer_alone():
    from gateway.platforms.event import _merge_retention_metadata
    a = SimpleNamespace(metadata={"other": {"flag": True}})
    _merge_retention_metadata(a, SimpleNamespace(metadata={"other": {"flag": False}, "plain": "x"}))
    assert a.metadata == {"other": {"flag": True}}


def _event(text, expires, mtype=MessageType.TEXT, media=None):
    return MessageEvent(text=text, message_type=mtype, media_urls=list(media or []),
                        media_types=["image/png"] * len(media or []),
                        metadata={"signal": {"expires_in_seconds": expires, "timestamp_ms": TS}})


def test_pending_text_merge_keeps_the_shortest_timer():
    from gateway.platforms.base import merge_pending_message_event
    pending = {}
    merge_pending_message_event(pending, "k", _event("one", 0), merge_text=True)
    merge_pending_message_event(pending, "k", _event("two", 3600), merge_text=True)
    assert pending["k"].text == "one\ntwo"
    assert pending["k"].metadata["signal"]["expires_in_seconds"] == 3600


def test_pending_media_merge_keeps_the_shortest_timer():
    from gateway.platforms.base import merge_pending_message_event
    pending = {}
    merge_pending_message_event(pending, "k", _event("", 86400, MessageType.PHOTO, ["/tmp/a.png"]))
    merge_pending_message_event(pending, "k", _event("", 60, MessageType.PHOTO, ["/tmp/b.png"]))
    assert pending["k"].media_urls == ["/tmp/a.png", "/tmp/b.png"]
    assert pending["k"].metadata["signal"]["expires_in_seconds"] == 60


@pytest.mark.asyncio
async def test_debounced_text_keeps_the_shortest_timer(monkeypatch):
    a = _adapter(monkeypatch)
    a._busy_text_debounce_seconds = a._busy_text_hard_cap_seconds = 60.0
    first, second = _event("one", 86400), _event("two", 60)
    first.source = second.source = a.build_source(chat_id=SENDER, chat_type="dm", user_id=SENDER)
    await a._queue_text_debounce("k", first)
    await a._queue_text_debounce("k", second)
    state = a._text_debounce_store()["k"]
    state.cancel_timer()
    assert state.event.text == "one\ntwo"
    assert state.event.metadata["signal"]["expires_in_seconds"] == 60


# --------------------------------------------- native admission keeps the facts

@pytest.mark.asyncio
async def test_signal_retention_facts_cross_native_admission(tmp_path, monkeypatch):
    from dataclasses import replace

    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_envelope import restore_native, snapshot_native
    from persistence.core.errors import AuthorityRefusal

    monkeypatch.setenv("SIGNAL_ALLOWED_USERS", SENDER)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = _adapter(monkeypatch)
    runner.adapters = {Platform.SIGNAL: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="codec")
    try:
        event = MessageEvent(text="hello", message_id="s1",
                             source=adapter.build_source(chat_id=SENDER, user_id=SENDER, chat_type="dm"))
        facts = {"expires_in_seconds": 3600, "timestamp_ms": TS, "attachment_ids": ["fakeAttachment001"]}
        for kept in (facts, {**facts, "expires_in_seconds": None}, {"expires_in_seconds": 0}):
            restored = restore_native(snapshot_native(runner, replace(event, metadata={"signal": kept})))
            assert restored.metadata == {"signal": kept}
        refused = [{"signal": {**facts, "text": "hello"}}, {"signal": facts, "arbitrary": 1}, {"signal": "x"},
                   {"signal": {"expires_in_seconds": True}}, {"signal": {"expires_in_seconds": -1}},
                   {"signal": {"attachment_ids": ["a", 1]}}, {"signal": {"attachment_ids": ["x" * 129]}},
                   {"whatsapp_from_owner": True}]
        for metadata in refused:
            with pytest.raises(AuthorityRefusal, match="invalid_params"):
                snapshot_native(runner, replace(event, metadata=metadata))
    finally:
        from persistence_assembly import close_stores_under
        close_stores_under(authority.persistence.scope.profile_dir)
