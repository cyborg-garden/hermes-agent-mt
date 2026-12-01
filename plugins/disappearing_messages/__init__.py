"""disappearing_messages — delete what the agent keeps from a chat on that chat's timer.

When a Signal chat has disappearing messages on, everything this agent stores
from it (messages and replies in state.db, attachments, session snapshots,
request dumps) is deleted on the same timer. Log lines from those chats keep
their routing details but lose the message preview.

Opt-in per agent: add ``disappearing_messages`` to ``plugins.enabled``.

Hooks:
  * ``pre_gateway_dispatch`` — read the timer the Signal adapter put in
    ``event.metadata["signal"]`` and record the chat and its attachments.
    Sender timestamps are never used; everything runs on this host's clock.
  * ``pre_tool_call`` — refuse long-term ``memory`` writes in a disappearing
    chat; memory is shared across chats and cannot expire with one of them.
  * ``pre_tool_call`` + ``post_tool_call`` — when ``write_file`` or ``patch``
    creates a file in a disappearing chat, put that file on the chat's timer.
    That includes calls made from inside ``execute_code``.
A background thread sweeps every ``DISAPPEARING_SWEEP_SECONDS`` (default 30).

Limits, stated plainly: this deletes our copies on this host. It cannot reach
other people's devices, Signal itself, model providers, external memory
providers, files a tool copied elsewhere, files made by a shell command, or
host backups. See README.md.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .retention import Retention

logger = logging.getLogger(__name__)

SUPPORTED_PLATFORMS = {"signal"}
# Long-term stores that are shared across chats and can't expire with one.
MEMORY_TOOLS = {"memory", "skill_manage", "remember_person"}
MEMORY_READ_ACTIONS = {"read", "list", "view", "search", "get"}
# Tools that create files. A file one of these creates in a disappearing chat
# goes on that chat's timer.
FILE_WRITE_TOOLS = {"write_file", "patch"}
MAX_PENDING_WRITES = 256

_retention: Optional[Retention] = None
_init_lock = threading.Lock()
_stop = threading.Event()
_filter: Optional["RedactFilter"] = None
_gateway_ref: Optional["weakref.ReferenceType"] = None
# (session, tool call) -> (platform, chat_id, steps) between the two tool hooks.
# platform and chat_id are None when the call came from a chat with no timer.
_pending_writes: Dict[Tuple[str, str], Tuple[Optional[str], Optional[str], List[Tuple[str, str]]]] = {}
_pending_lock = threading.Lock()
# Tools called from inside one of these arrive without a session id, only the
# task id of the call that started them.
NESTING_TOOLS = {"execute_code"}
# task id -> session id, while a nesting tool runs
_task_sessions: Dict[str, str] = {}
SWEEPER_THREAD_NAME = "disappearing-sweeper"


def _home() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME", "~/.hermes")).expanduser()


def _get() -> Retention:
    global _retention
    with _init_lock:
        if _retention is None:
            home = _home()
            _retention = Retention(home=home, state_db=home / "state.db")
        return _retention


# --------------------------------------------------------------------- logging

_PREVIEW_RE = re.compile(r"\b(msg|reply_to_text)=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")")
_CHAT_RE = re.compile(r"\bchat=([^\s,;)\]]+)")
_SESSION_RE = re.compile(r"\bsession=([^\s,;)\]]+)")


class RedactFilter(logging.Filter):
    """Blank message previews in log lines about a disappearing chat."""

    def __init__(self) -> None:
        super().__init__("disappearing_messages")
        self.chats: Set[str] = set()

    def _session_is_disappearing(self, sid: str) -> bool:
        # Never touch state.db from inside logging: use the map sweeps keep.
        r = _retention
        owner = r.session_owner.get(sid) if r is not None else None
        return bool(owner and owner[1] in self.chats)

    def filter(self, record: logging.LogRecord) -> bool:
        if not self.chats:
            return True
        try:
            text = record.getMessage()
        except Exception:
            return True
        if "msg=" not in text and "reply_to_text=" not in text:
            return True
        m = _CHAT_RE.search(text)
        hit = bool(m and m.group(1) in self.chats)
        if not hit:
            s = _SESSION_RE.search(text)
            hit = bool(s and self._session_is_disappearing(s.group(1)))
        if hit:
            record.msg = _PREVIEW_RE.sub(lambda mm: f"{mm.group(1)}='<disappearing>'", text)
            record.args = None
        return True


def _install_filter() -> None:
    """Attach to every handler so records from child loggers are covered."""
    global _filter
    if _filter is None:
        _filter = RedactFilter()
    seen = set()
    for lg in [logging.getLogger()] + [
        logging.getLogger(n) for n in list(logging.root.manager.loggerDict)
    ]:
        for h in getattr(lg, "handlers", []):
            if id(h) in seen:
                continue
            seen.add(id(h))
            if _filter not in h.filters:
                h.addFilter(_filter)


def _refresh_filter_chats() -> None:
    if _filter is None:
        return
    r = _get()
    _filter.chats = {cid for plat, cid in r.chats() if r.is_disappearing(plat, cid)}


# --------------------------------------------------------------------- hooks

def _platform_name(source: Any) -> str:
    plat = getattr(source, "platform", None)
    return str(getattr(plat, "value", plat) or "").lower()


def _on_pre_gateway_dispatch(event: Any = None, gateway: Any = None, session_store: Any = None, **_: Any):
    try:
        source = getattr(event, "source", None)
        platform = _platform_name(source)
        if platform not in SUPPORTED_PLATFORMS:
            return None
        chat_id = getattr(source, "chat_id", None)
        if not chat_id:
            return None
        meta = (getattr(event, "metadata", None) or {}).get(platform) or {}
        if "expires_in_seconds" not in meta:
            return None  # adapter predates the timer field
        global _gateway_ref
        if gateway is not None:
            try:
                _gateway_ref = weakref.ref(gateway)
            except TypeError:
                pass
        if session_store is not None and getattr(session_store, "sessions_dir", None):
            r = _get()
            d = Path(session_store.sessions_dir)
            if d not in r.dump_dirs:
                r.dump_dirs.append(d)
        # Sender timestamps are deliberately not used: they can be wrong or forged.
        ttl = _get().observe(
            platform,
            chat_id,
            meta.get("expires_in_seconds"),
            list(getattr(event, "media_urls", None) or []),
            sender=getattr(source, "user_id", None),
            signal_attachment_ids=list(meta.get("attachment_ids") or []),
        )
        if _filter is not None:
            if ttl and ttl > 0:
                _filter.chats.add(chat_id)
            else:
                _filter.chats.discard(chat_id)
        _install_filter()
    except Exception:
        # Never block a message; the sweep is the safety net.
        logger.exception("disappearing: could not record a message")
    return None


# What a file-tool call may do to one path.
NEW, TOUCH, RELEASE, UNDER = "new", "touch", "release", "under"
ANYWAY = "anyway"  # in a RELEASE step's third slot: release whatever the tool reports
# Reported when the harness stopped waiting for a call. The tool may still
# write after this, so an ordinary chat's call lets go of the file now.
STILL_RUNNING = frozenset({"timeout", "cancelled"})
# (what, path, ident of what the call writes there, when it writes the whole file)
_Step = Tuple[str, str, Optional[str]]


def _resolve_written(path: str, task_id: str) -> Optional[str]:
    """Where a file tool will write ``path``, if that is on this filesystem."""
    if not path:
        return None
    try:
        from tools import file_tools
        if file_tools._uses_container_paths(task_id or "default"):
            return None  # written inside a sandbox we can't see or delete from
        return str(file_tools._resolve_path_for_task(path, task_id or "default"))
    except Exception:
        p = Path(path).expanduser()
        return str(p) if p.is_absolute() else None


def _write_targets(tool_name: str, args: Dict[str, Any],
                   task_id: str) -> Tuple[List[Tuple[str, Optional[str]]], List[str]]:
    """Two lists. First: (path, text) for each file the call writes in place,
    where text is the whole content the call puts there, or None when it only
    edits part of the file. Empty when we don't follow the call. Second: every
    path a call we don't follow names.

    Followed: ``write_file``, a ``patch`` on one path, and a multi-file patch
    made only of Add and Update headers. Each of those writes new text at the
    path it names and nothing else.

    Only a call that writes the whole file (``write_file``, an Add header) can
    create one, and we know exactly what it wrote. An edit of part of a file
    can't create one, so if a file turns up at a path such a call found empty,
    something else put it there and it isn't the chat's.

    Not followed: a multi-file patch with a Move or Delete header. A move
    carries a file's content to another path (or into a folder, or onto a file
    that was already there), and what ends up where depends on the order the
    tool applies the headers. Guessing wrong would put a file that was there
    before on the timer, so nothing in such a call is tracked, and every
    written file at or under a path it names stops being tracked before it
    runs: afterwards we can't say whose content is at any of those paths.
    """
    paths: List[Tuple[str, Optional[str]]] = []
    if tool_name == "patch" and str(args.get("mode") or "") == "patch":
        text = args.get("patch")
        if not isinstance(text, str):
            return [], []
        try:
            from tools.patch_parser import OperationType, parse_v4a_patch
            operations, error = parse_v4a_patch(text)
        except Exception:
            return [], []
        if error or any(op.operation not in (OperationType.ADD, OperationType.UPDATE) for op in operations):
            named: List[str] = []
            for op in operations or []:
                for raw in (op.file_path, op.new_path):
                    resolved = _resolve_written(str(raw), task_id) if raw else None
                    if resolved and resolved not in named:
                        named.append(resolved)
            return [], named
        for op in operations:
            added = None
            if op.operation is OperationType.ADD:
                # Exactly what the tool writes for an Add: its "+" lines joined.
                added = "\n".join(
                    line.content for hunk in op.hunks for line in hunk.lines if line.prefix == "+"
                )
            paths.append((str(op.file_path), added))
    elif args.get("path"):
        content = args.get("content") if tool_name == "write_file" else None
        paths = [(str(args["path"]), content if isinstance(content, str) else None)]
    out: Dict[str, Optional[str]] = {}
    twice: Set[str] = set()
    for path, whole in paths:
        resolved = _resolve_written(path, task_id)
        if not resolved:
            continue
        if resolved in out:
            twice.add(resolved)  # named twice: what ends up there isn't one header's text
        out[resolved] = whole
    return [(path, None if path in twice else whole) for path, whole in out.items()], []


def _session_for(session_id: str, task_id: str) -> str:
    if session_id:
        return session_id
    with _pending_lock:
        return _task_sessions.get(task_id or "", "")


def _write_key(session_id: str, tool_call_id: str, tool_name: str) -> Tuple[str, str]:
    # Call ids repeat across sessions (some are a hash of the call), so the
    # session is part of the key.
    return (session_id or "", tool_call_id or tool_name)


def _note_file_write(tool_name: str, args: Dict[str, Any], session_id: str,
                     task_id: str, tool_call_id: str) -> None:
    """Before a file tool runs: work out what the call will do to our records.

    In a disappearing chat:
      * a path that isn't there yet, which this call writes in full, is a new
        file, tracked once the tool reports it made it;
      * a file we already track stays tracked after the edit.
    In an ordinary chat:
      * writing to a file makes it that chat's own: once the tool reports
        success we stop tracking whatever written file is at the path, so the
        timer can never delete an ordinary chat's work. This is decided when
        the write lands, not before, because a disappearing chat's write to
        the same path can be recorded in between. A write that failed, was
        blocked, cancelled or timed out leaves the file on the timer.

    A file that existed before a disappearing chat touched it is never
    tracked. "Track" always means the file at the path still holds what we
    recorded; a row left by a file since replaced or removed is dropped.
    """
    session_id = _session_for(session_id, task_id)
    key = _write_key(session_id, tool_call_id, tool_name)
    with _pending_lock:
        _pending_writes.pop(key, None)  # a call that never finished must not leak into this one
    r = _get()
    owner = r.session_chat(session_id) if session_id else None
    timed = bool(owner and owner[0] in SUPPORTED_PLATFORMS and r.is_disappearing(*owner))
    steps: List[_Step] = []
    targets, unfollowed = _write_targets(tool_name, args, task_id)
    multi = tool_name == "patch" and str(args.get("mode") or "") == "patch"
    if unfollowed:
        try:
            r.forget_under(unfollowed)
        except Exception:
            logger.warning("disappearing: could not read the ledger for a file write", exc_info=True)
        # And again once it has run: a disappearing chat's write to one of
        # these paths can be recorded while this call waits its turn.
        steps.extend((UNDER, path, None) for path in unfollowed)
    for path, whole in targets:
        expected = r.text_ident(whole) if whole is not None else None
        exists = os.path.lexists(path)
        try:
            if not exists:
                r.forget_file(path)  # nothing is there: any row for it is left over
            elif timed and r.tracks_file(path):
                steps.append((TOUCH, path, expected))
        except Exception:
            logger.warning("disappearing: could not read the ledger for a file write", exc_info=True)
        # An ordinary chat's write always lets go of the path when it lands,
        # tracked right now or not: a disappearing chat's write to the same
        # path may be recorded while this one is still waiting its turn.
        if not timed:
            # A multi-file patch can fail part way with this file already
            # rewritten, so for one of those the release doesn't wait for "ok".
            # A single call can also report an error after it wrote (a check
            # afterwards failed, a write stopped part way), so we note what
            # the file held before: an error with the content changed is
            # treated as a write. Noted whether or not the file is tracked
            # yet, for the reason above.
            before = ANYWAY if multi else None
            if not multi and exists:
                try:
                    before = r.file_ident(path)
                except Exception:
                    before = None  # unreadable: an error then leaves the file on the timer
            steps.append((RELEASE, path, before))
        # Decided without the ledger, so a busy ledger can't leave a new file untracked.
        if not exists and timed and expected is not None:
            steps.append((NEW, path, expected))
    if not steps:
        return
    chat = owner if timed else None
    with _pending_lock:
        while len(_pending_writes) >= MAX_PENDING_WRITES:
            _pending_writes.pop(next(iter(_pending_writes)))
        _pending_writes[key] = (chat[0] if chat else None, chat[1] if chat else None, steps)


def _on_post_tool_call(tool_name: str = "", session_id: str = "", tool_call_id: str = "",
                       task_id: str = "", status: Optional[str] = None, **_: Any):
    if tool_name in NESTING_TOOLS:
        with _pending_lock:
            _task_sessions.pop(task_id or "", None)
        return None
    if tool_name not in FILE_WRITE_TOOLS:
        return None
    session_id = _session_for(session_id, task_id)
    with _pending_lock:
        pending = _pending_writes.pop(_write_key(session_id, tool_call_id, tool_name), None)
    if not pending:
        return None
    platform, chat_id, steps = pending
    if status in STILL_RUNNING and platform is None:
        # The tool reports again when it does finish. An ordinary chat's
        # call lets go of its paths a second time then: a disappearing chat
        # may have made a file there in between, which the late write lands on.
        late = [(what, path, ANYWAY) for what, path, _ in steps if what in (RELEASE, UNDER)]
        if late:
            with _pending_lock:
                while len(_pending_writes) >= MAX_PENDING_WRITES:
                    _pending_writes.pop(next(iter(_pending_writes)))
                _pending_writes[_write_key(session_id, tool_call_id, tool_name)] = (None, None, late)
    for what, path, expected in steps:
        try:
            r = _get()
            if what == UNDER:
                r.forget_under([path])
                continue
            if what == RELEASE:
                if status == "ok" or expected == ANYWAY or status in STILL_RUNNING:
                    r.forget_file(path, written_only=True)
                elif expected is not None and r.file_ident(path) != expected:
                    # Reported an error, but the file isn't what it was: it wrote.
                    r.forget_file(path, written_only=True)
                else:
                    # Failed, blocked, cancelled or timed out: still ours unless it changed anyway.
                    r.tracks_file(path)
                continue
            if not os.path.isfile(path) or os.path.islink(path):
                continue
            if what == NEW:
                # Only when the tool says it wrote the file: after a refused or
                # failed write, whatever is at the path came from somewhere else.
                if status == "ok":
                    # We never record what happens to be on disk: the file must
                    # hold exactly what this call wrote.
                    r.track_file(platform, chat_id, path, expected=expected)
            elif what == TOUCH:
                if status == "ok":
                    r.touch_file(path, platform, chat_id, expected=expected)
                else:
                    r.tracks_file(path)  # nothing was written: ours only if unchanged
        except Exception:
            logger.warning("disappearing: could not put a written file on the timer", exc_info=True)
    return None


def _on_pre_tool_call(tool_name: str = "", args: Optional[Dict[str, Any]] = None,
                      session_id: str = "", task_id: str = "", tool_call_id: str = "", **_: Any):
    if tool_name in NESTING_TOOLS:
        if session_id and task_id:
            with _pending_lock:
                while len(_task_sessions) >= MAX_PENDING_WRITES:
                    _task_sessions.pop(next(iter(_task_sessions)))
                _task_sessions[task_id] = session_id
        return None
    if tool_name in FILE_WRITE_TOOLS:
        try:
            _note_file_write(tool_name, args or {}, session_id, task_id, tool_call_id)
        except Exception:
            # Never block a write over bookkeeping.
            logger.warning("disappearing: could not check a file write", exc_info=True)
        return None
    if tool_name not in MEMORY_TOOLS:
        return None
    action = str((args or {}).get("action") or "").lower()
    if action in MEMORY_READ_ACTIONS:
        return None
    block = {
        "action": "block",
        "message": (
            "This chat has disappearing messages on, so nothing from it is saved to "
            "long-term memory or skills. Carry on without saving it."
        ),
    }
    try:
        owner = _get().session_chat(session_id)
        if owner and owner[0] in SUPPORTED_PLATFORMS and _get().is_disappearing(*owner):
            return block
    except Exception:
        # If we can't tell, don't save: the safeguard fails closed.
        logger.warning("disappearing: could not check a memory write; refusing it", exc_info=True)
        return block
    return None


# --------------------------------------------------------------------- sweeper

def _sweep_interval() -> float:
    try:
        return max(5.0, float(os.environ.get("DISAPPEARING_SWEEP_SECONDS", "30")))
    except ValueError:
        return 30.0


def _evict(session_keys) -> None:
    """Drop cached agents so nothing deleted lingers in memory (e.g. a summary)."""
    gw = _gateway_ref() if _gateway_ref is not None else None
    evict = getattr(gw, "_evict_cached_agent", None)
    if evict is None:
        return
    for key in session_keys:
        try:
            evict(key)
        except Exception:
            logger.debug("disappearing: could not evict a cached agent", exc_info=True)


def _sweep_once() -> None:
    result = _get().sweep()
    if result.touched_session_keys:
        _evict(result.touched_session_keys)
    _refresh_filter_chats()
    _install_filter()


def _sweep_loop() -> None:
    interval = _sweep_interval()
    while True:
        # First pass straight away: anything that fell due while we were down.
        try:
            _sweep_once()
        except Exception:
            logger.exception("disappearing: sweep failed; will retry")
        if _stop.wait(interval):
            return


def _start_sweeper() -> None:
    """One sweeper per process, even if the plugin module is loaded again."""
    for t in threading.enumerate():
        if t.name == SWEEPER_THREAD_NAME and t.is_alive():
            return
    threading.Thread(target=_sweep_loop, name=SWEEPER_THREAD_NAME, daemon=True).start()


def _on_signal_untracked(chat_id: str, sender: str, meta: Dict[str, Any]) -> None:
    """An attachment-only Signal message that never became a turn."""
    try:
        _get().observe(
            "signal", chat_id, meta.get("expires_in_seconds"),
            sender=sender, signal_attachment_ids=list(meta.get("attachment_ids") or []),
        )
    except Exception:
        logger.exception("disappearing: could not record an attachment-only message")


def _listen_to_signal() -> None:
    try:
        from gateway.platforms import signal as signal_adapter
    except Exception:
        return
    listeners = getattr(signal_adapter, "RETENTION_LISTENERS", None)
    if listeners is None:
        return
    # A reload must not add a second listener.
    listeners[:] = [fn for fn in listeners if getattr(fn, "__name__", "") != "_on_signal_untracked"]
    listeners.append(_on_signal_untracked)


def register(ctx) -> None:
    ctx.register_hook("pre_gateway_dispatch", _on_pre_gateway_dispatch)
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    _listen_to_signal()
    _install_filter()
    _refresh_filter_chats()
    _start_sweeper()
