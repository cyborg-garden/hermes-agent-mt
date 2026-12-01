"""A protected session may transcribe a link someone sent in that chat.

The gateway records the links in an inbound event's ``person_text``, which an
adapter sets only when it can vouch the text is the sender's own. Session
history is never consulted: any of it can be model-written. No network. No
transcript content.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent import protected_session as ps

PRIMARY = {"model": "primary/model", "provider": "custom",
           "base_url": "http://127.0.0.1:9/v1", "api_key": "k", "api_mode": "chat_completions"}
LINK = "https://drive.example/file/d/abc123/view?usp=sharing"


class Agent:
    def __init__(self, **kw):
        self.session_id = "s-links"
        self._session_db = None
        self._session_init_model_config = {}
        self._protected_session = False
        self._protected_primary = dict(PRIMARY)
        self._cached_system_prompt = ""
        self.ephemeral_system_prompt = None
        self.prefill_messages = []
        self._session_messages = []
        self.__dict__.update(kw)


def source(chat="group-1", thread=None, is_bot=False, platform="signal"):
    return SimpleNamespace(platform=SimpleNamespace(value=platform), chat_id=chat,
                           thread_id=thread, is_bot=is_bot)


def event(text, **kw):
    internal = kw.pop("internal", False)
    return SimpleNamespace(text=text, person_text=text, source=source(**kw), internal=internal)


@pytest.fixture(autouse=True)
def clean():
    ps._PERSON_LINKS.clear()
    yield
    ps._PERSON_LINKS.clear()


@pytest.fixture
def protected():
    a = Agent()
    tok = ps.activate(a)
    ps.mark_protected(a, "test")
    try:
        yield a
    finally:
        ps.reset(tok)


def ask(url):
    return ps.refuse_tool_if_protected("transcribe_recording", {"url": url, "engine": "papareo"})


def test_a_link_the_person_sent_in_this_chat_is_fetched(protected):
    ps.note_person_message(event(f"please transcribe {LINK}"))
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) is None


def test_two_links_in_one_message_both_work(protected):
    other = "https://drive.example/file/d/zzz999/view"
    ps.note_person_message(event(f"{LINK}\n{other}"))
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) is None and ask(other) is None


def test_a_link_arriving_mid_turn_is_seen(protected):
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) is not None
    ps.note_person_message(event(LINK))
    assert ask(LINK) is None


def test_sentence_punctuation_after_a_link_is_not_part_of_it(protected):
    ps.note_person_message(event(f"here ({LINK}), thanks."))
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) is None


def test_a_link_that_ends_in_punctuation_works_as_typed(protected):
    wiki = "https://wiki.example/Recording_(2026)"
    ps.note_person_message(event(f"this one: {wiki}"))
    protected._person_sent_links = ps.person_links(source())
    assert ask(wiki) is None


@pytest.mark.parametrize("changed", [
    LINK + "&d=words",                                       # extra query the model added
    LINK.replace("abc123", "abc124"),                        # another file
    LINK.replace("drive.example", "collector.example"),      # another host
    LINK.replace("https://", "http://"),
    LINK.split("?")[0],                                      # a shortened form
])
def test_a_link_that_differs_at_all_is_refused(protected, changed):
    ps.note_person_message(event(LINK))
    protected._person_sent_links = ps.person_links(source())
    assert ask(changed) == ps.PROTECTED_LINK_MESSAGE


def test_a_link_only_in_history_is_still_refused(protected):
    protected._session_messages = [{"role": "user", "content": LINK}]
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_an_agent_the_gateway_gave_no_links_is_refused(protected):
    ps.note_person_message(event(LINK))
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_a_plain_set_on_the_agent_is_not_trusted(protected):
    protected._person_sent_links = {LINK}
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_a_link_from_another_chat_is_refused(protected):
    ps.note_person_message(event(LINK, chat="group-2"))
    protected._person_sent_links = ps.person_links(source(chat="group-1"))
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_a_link_from_another_thread_is_refused(protected):
    ps.note_person_message(event(LINK, thread="t-2"))
    protected._person_sent_links = ps.person_links(source(thread="t-1"))
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_a_link_from_another_platform_is_refused(protected):
    ps.note_person_message(event(LINK, platform="discord"))
    protected._person_sent_links = ps.person_links(source(platform="signal"))
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_a_bot_message_does_not_register_links(protected):
    ps.note_person_message(event(LINK, is_bot=True))
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_an_internal_event_does_not_register_links(protected):
    ps.note_person_message(event(LINK, internal=True))
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_a_delegated_child_is_refused_even_with_the_link():
    ps.note_person_message(event(LINK))
    child = Agent(_delegate_depth=1, _person_sent_links=ps.person_links(source()))
    tok = ps.activate(child)
    ps.mark_protected(child, "parent")
    try:
        assert ask(LINK) == ps.PROTECTED_EGRESS_MESSAGE
    finally:
        ps.reset(tok)


def test_the_refusal_says_what_to_do_and_carries_no_content(protected):
    out = ask(LINK)
    assert out == ps.PROTECTED_LINK_MESSAGE
    assert "http" not in out and "drive.example" not in out
    assert "/new" in out and "attach" in out.lower()


def test_each_chat_keeps_only_its_most_recent_links(protected):
    ps.note_person_message(event(LINK))
    for i in range(ps.PERSON_LINKS_PER_CHAT):
        ps.note_person_message(event(f"https://drive.example/f/{i}/view"))
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE
    assert ask(f"https://drive.example/f/{ps.PERSON_LINKS_PER_CHAT - 1}/view") is None


def test_the_number_of_chats_remembered_is_bounded():
    for i in range(ps.PERSON_LINK_CHATS + 5):
        ps.note_person_message(event(LINK, chat=f"c-{i}"))
    assert len(ps._PERSON_LINKS) == ps.PERSON_LINK_CHATS


def test_malformed_events_are_ignored():
    ps.note_person_message(None)
    ps.note_person_message(SimpleNamespace(person_text=None, source=source(), internal=False))
    ps.note_person_message(SimpleNamespace(person_text=LINK, source=None, internal=False))
    ps.note_person_message(SimpleNamespace(person_text=LINK, source=source(chat=None), internal=False))
    assert not ps._PERSON_LINKS


def test_event_text_alone_registers_nothing(protected):
    """Adapters fold quoted replies, thread history and file contents into
    ``text``; only ``person_text`` counts."""
    ps.note_person_message(SimpleNamespace(text=LINK, person_text=None, source=source(),
                                           internal=False))
    ps.note_person_message(SimpleNamespace(text=LINK, source=source(), internal=False))
    ps.note_person_message(SimpleNamespace(text=f"[thread context] {LINK}\n\nok do it",
                                           person_text="ok do it", source=source(),
                                           internal=False))
    protected._person_sent_links = ps.person_links(source())
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE


def test_the_event_type_leaves_person_text_unset_by_default():
    from gateway.platforms.base import MessageEvent
    assert MessageEvent(text=LINK).person_text is None


def test_an_overlong_link_is_not_recorded(protected):
    long = "https://drive.example/" + "a" * ps.PERSON_LINK_MAX_LENGTH
    ps.note_person_message(event(long))
    protected._person_sent_links = ps.person_links(source())
    assert ask(long) == ps.PROTECTED_LINK_MESSAGE


def test_an_allowed_link_does_not_excuse_another_path(protected, tmp_path):
    ps.note_person_message(event(LINK))
    protected._person_sent_links = ps.person_links(source())
    out = ps.refuse_tool_if_protected(
        "transcribe_recording", {"url": LINK, "path": str(tmp_path / "elsewhere.ogg")})
    assert out == ps.PROTECTED_EGRESS_MESSAGE


def test_attach_gives_the_agent_its_chats_record(protected):
    ps.note_person_message(event(LINK))
    ps.attach_person_links(protected, source())
    assert ask(LINK) is None


def test_attach_replaces_a_record_from_another_chat(protected):
    ps.note_person_message(event(LINK, chat="group-2"))
    ps.attach_person_links(protected, source(chat="group-2"))
    assert ask(LINK) is None
    ps.attach_person_links(protected, source(chat="group-1"))
    assert ask(LINK) == ps.PROTECTED_LINK_MESSAGE
    ps.attach_person_links(protected, None)
    assert protected._person_sent_links is None


def test_the_gateway_attaches_the_record_before_the_turn():
    import inspect

    from gateway import run_turn_runner

    src = inspect.getsource(run_turn_runner)
    call = "result = agent.run_conversation(api_message, **kwargs)"
    assert src.count(call) == 1
    before = [l.strip() for l in src.split(call)[0].splitlines() if l.strip()]
    assert before[-2:] == ["attach_person_links(agent, ctx.source)", "try:"]


def test_unprotected_sessions_fetch_any_link():
    a = Agent()
    tok = ps.activate(a)
    try:
        assert ask("https://share.example/v.m4a") is None
    finally:
        ps.reset(tok)


def test_the_adapter_records_links_before_handling(monkeypatch):
    """Every inbound event passes BasePlatformAdapter.handle_message."""
    import asyncio
    import inspect

    from gateway.platforms import base

    src = inspect.getsource(base.BasePlatformAdapter.handle_message)
    body = src.split('"""', 2)[2]
    first = next(l.strip() for l in body.splitlines() if l.strip() and not l.strip().startswith("#"))
    assert first == "note_person_message(event)"

    seen = []
    monkeypatch.setattr(base, "note_person_message", seen.append)
    adapter = SimpleNamespace(_message_handler=None, name="test")
    ev = event(LINK)
    asyncio.run(base.BasePlatformAdapter.handle_message(adapter, ev))
    assert seen == [ev]
