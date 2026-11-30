"""A mention the agent chooses not to answer leaves the Discord channel untouched (#245).

The auto-thread opens on the turn's first visible send, not when the mention arrives. A turn that
ends in intentional silence (``NO_REPLY`` / ``[SILENT]``) therefore never creates a thread, never
renames one, and clears its 👀 without stamping ✅.
"""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.session import SessionSource, build_session_key
from tests.gateway.test_discord_free_response import (
    FakeTextChannel,
    FakeThread,
    _ensure_discord_mock,
)

_ensure_discord_mock()

import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter

MESSAGE_ID = 555
PARENT_ID = 789


class _CreatedThread(FakeThread):
    """The thread ``message.create_thread`` returns: it carries the starter message's id."""

    def __init__(self, parent, name="what broke?"):
        super().__init__(channel_id=MESSAGE_ID, name=name, parent=parent)
        self.send = AsyncMock(return_value=SimpleNamespace(id=9001))
        self.edits = []

    async def edit(self, *, name, reason=None):
        self.edits.append(name)
        self.name = name


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(discord_platform.discord, "Thread", FakeThread, raising=False)
    monkeypatch.setattr(discord_platform, "DISCORD_AVAILABLE", True)
    for var in ("DISCORD_REQUIRE_MENTION", "DISCORD_AUTO_THREAD", "DISCORD_NO_THREAD_CHANNELS",
                "DISCORD_FREE_RESPONSE_CHANNELS", "DISCORD_ALLOWED_CHANNELS", "DISCORD_IGNORED_CHANNELS",
                "DISCORD_OBSERVE_UNMENTIONED", "DISCORD_REACTIONS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISCORD_REQUIRE_MENTION", "false")
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._text_batch_delay_seconds = 0
    adapter._discord_history_backfill = lambda: False
    adapter.handle_message = AsyncMock()
    return adapter


def _wire(adapter, parent, thread):
    """A client that knows the parent channel, and the thread only once it exists."""
    created = {"thread": None}

    def get_channel(channel_id):
        if channel_id == PARENT_ID:
            return parent
        if created["thread"] is not None and channel_id == created["thread"].id:
            return created["thread"]
        return None

    async def fetch_channel(channel_id):
        raise LookupError(f"Unknown Channel {channel_id}")  # a not-yet-created thread id

    async def create(_message):
        await asyncio.sleep(0)
        created["thread"] = thread
        return adapter._stamp_auto_thread_name(thread, thread.name)

    adapter._client = SimpleNamespace(
        user=SimpleNamespace(id=999), get_channel=get_channel, fetch_channel=fetch_channel,
        http=SimpleNamespace(request=AsyncMock()),
    )
    adapter._auto_create_thread = AsyncMock(side_effect=create)
    return created


def _mention(parent):
    return SimpleNamespace(
        id=MESSAGE_ID, content="what broke?", mentions=[], attachments=[], reference=None,
        created_at=datetime.now(UTC), channel=parent, guild=parent.guild,
        author=SimpleNamespace(id=42, display_name="Alice", name="alice", bot=False),
        type=discord_platform.discord.MessageType.default,
    )


async def _ingest(adapter):
    parent = FakeTextChannel(channel_id=PARENT_ID, name="ops")
    parent.guild = SimpleNamespace(id=1, name="Hermes Server")
    parent.send = AsyncMock(return_value=SimpleNamespace(id=7))
    thread = _CreatedThread(parent)
    created = _wire(adapter, parent, thread)
    await adapter._handle_message(_mention(parent))
    event = adapter.handle_message.await_args.args[0]
    return event, parent, thread, created


@pytest.mark.asyncio
async def test_mention_does_not_create_a_thread_before_the_agent_speaks(adapter):
    event, parent, _thread, _created = await _ingest(adapter)

    adapter._auto_create_thread.assert_not_awaited()
    parent.send.assert_not_awaited()
    source = event.source
    # Keyed on the thread the reply WILL open, exactly as an in-thread follow-up is keyed.
    assert (source.chat_type, source.chat_id, source.thread_id) == ("thread", str(MESSAGE_ID), str(MESSAGE_ID))
    assert source.parent_chat_id == str(PARENT_ID)
    assert source.auto_thread_created is True
    assert source.auto_thread_initial_name == "what broke?"
    assert source.chat_name == "Hermes Server / #ops / what broke?"
    follow_up = SessionSource(
        platform=Platform.DISCORD, chat_id=str(MESSAGE_ID), chat_type="thread",
        thread_id=str(MESSAGE_ID), user_id="42",
    )
    assert build_session_key(source) == build_session_key(follow_up)


@pytest.mark.asyncio
async def test_first_send_opens_the_thread_once_and_delivers_into_it(adapter):
    event, parent, thread, _created = await _ingest(adapter)

    results = await asyncio.gather(
        adapter.send(event.source.chat_id, "first", metadata={"thread_id": event.source.thread_id}),
        adapter.send(event.source.chat_id, "second", metadata={"thread_id": event.source.thread_id}),
    )

    assert all(r.success for r in results)
    adapter._auto_create_thread.assert_awaited_once()
    assert [c.kwargs["content"] for c in thread.send.await_args_list] == ["first", "second"]
    parent.send.assert_not_awaited()
    assert str(thread.id) in adapter._threads  # follow-ups in the new thread need no mention

    await adapter.send(event.source.chat_id, "third")
    adapter._auto_create_thread.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_thread_creation_at_send_time_warns_once_and_never_posts_inline(adapter):
    event, parent, thread, _created = await _ingest(adapter)
    adapter._auto_create_thread = AsyncMock(return_value=None)

    first = await adapter.send(event.source.chat_id, "reply")
    second = await adapter.send(event.source.chat_id, "reply again")

    assert not first.success and not second.success
    adapter._auto_create_thread.assert_awaited_once()
    # #20243: the reply is never dumped into the parent channel; one short warning is.
    assert parent.send.await_count == 1
    assert "reply" not in str(parent.send.await_args)
    thread.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_typing_waits_for_the_thread(adapter):
    event, _parent, _thread, _created = await _ingest(adapter)

    await adapter.send_typing(event.source.chat_id)
    await asyncio.sleep(0)

    adapter._client.http.request.assert_not_awaited()
    assert event.source.chat_id not in adapter._typing_tasks


@pytest.mark.asyncio
async def test_rename_of_an_unopened_thread_waits_for_the_first_send(adapter):
    event, _parent, thread, _created = await _ingest(adapter)
    guard = event.source.auto_thread_initial_name

    assert await adapter.rename_thread(event.source.thread_id, "Database outage", only_if_current_name=guard) is False
    adapter._auto_create_thread.assert_not_awaited()  # a rename alone never opens the thread
    assert thread.edits == []

    await adapter.send(event.source.chat_id, "here is what broke")
    for _ in range(5):
        await asyncio.sleep(0)
    assert thread.edits == ["Database outage"]


@pytest.mark.asyncio
async def test_silent_turn_never_opens_or_renames_the_thread(adapter):
    event, parent, thread, _created = await _ingest(adapter)
    guard = event.source.auto_thread_initial_name

    await adapter.rename_thread(event.source.thread_id, "Agent Reply Discretion", only_if_current_name=guard)
    event._intentional_silence = True
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    for _ in range(5):
        await asyncio.sleep(0)

    adapter._auto_create_thread.assert_not_awaited()
    parent.send.assert_not_awaited()
    assert thread.edits == []


def _reaction_event(raw_message):
    return MessageEvent(
        text="hello", message_type=MessageType.TEXT, raw_message=raw_message, message_id="1",
        source=SessionSource(platform=Platform.DISCORD, chat_id="123", chat_type="group", user_id="42"),
    )


@pytest.mark.asyncio
async def test_silent_turn_clears_the_eyes_without_a_check_mark(adapter):
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=999))
    raw = SimpleNamespace(add_reaction=AsyncMock(), remove_reaction=AsyncMock())

    async def handler(event):
        event._intentional_silence = True  # as the gateway stamps a NO_REPLY turn
        return ""

    async def hold_typing(_chat_id, interval=2.0, metadata=None):
        await asyncio.Event().wait()

    adapter.set_message_handler(handler)
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id="9"))
    adapter._keep_typing = hold_typing
    event = _reaction_event(raw)
    await adapter._process_message_background(event, build_session_key(event.source))

    assert [c.args for c in raw.add_reaction.await_args_list] == [("👀",)]
    assert [c.args for c in raw.remove_reaction.await_args_list] == [("👀", adapter._client.user)]
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_turn_that_replies_still_gets_its_check_mark(adapter):
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=999))
    raw = SimpleNamespace(add_reaction=AsyncMock(), remove_reaction=AsyncMock())
    event = _reaction_event(raw)

    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)

    assert [c.args for c in raw.add_reaction.await_args_list] == [("✅",)]


@pytest.mark.asyncio
async def test_gateway_marks_a_silent_turn_on_the_event():
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin

    class _Runner(GatewayTurnPersistenceMixin):
        def _delivery_adapter_for(self, source):
            return None

        def _should_send_voice_reply(self, *args, **kwargs):
            return False

    source = SessionSource(platform=Platform.DISCORD, chat_id="1", chat_type="thread", thread_id="1")
    entry = SimpleNamespace(session_id="s1")

    silent = MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id="1")
    out = await _Runner()._hmwa_deliver_turn_response(
        silent, source, entry, "k", None, {"final_response": "NO_REPLY"}, [], "NO_REPLY", None, True)
    assert out == ""
    assert silent._intentional_silence is True

    spoken = MessageEvent(text="hi", message_type=MessageType.TEXT, source=source, message_id="2")
    await _Runner()._hmwa_deliver_turn_response(
        spoken, source, entry, "k", None, {"final_response": "hello"}, [], "hello", None, False)
    assert getattr(spoken, "_intentional_silence", False) is False
