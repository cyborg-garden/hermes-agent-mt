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
_pending_writes: Dict[Tuple[str, str], Tuple[Optional[str], Optional[str], List[Tuple[str, str, Optional[str]]]]] = {}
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


_ADD_RE = re.compile(r"^\*\*\*\s*Add\s+File:\s*(.+)$", re.MULTILINE)
_UPDATE_RE = re.compile(r"^\*\*\*\s*Update\s+File:\s*(.+)$", re.MULTILINE)
_DELETE_RE = re.compile(r"^\*\*\*\s*Delete\s+File:\s*(.+)$", re.MULTILINE)
_MOVE_RE = re.compile(r"^\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)$", re.MULTILINE)

# What a file-tool call may do to one path.
NEW, TOUCH, MOVE, RELEASE, OURS = "new", "touch", "move", "release", "ours"
# (what, path, moved_from or, for OURS, the latest deadline allowed)
_Step = Tuple[str, str, Any]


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
    """((path, moved_from) for each file this call may write, files named twice or []).

    A multi-file patch can name one file in two headers (add it and move
    something onto it, move it away and add it again). What ends up at such a
    path depends on the order the tool applies them, which can't be judged
    before it runs. For such a call the second value is every file it names.
    """
    found: List[Tuple[str, Optional[str]]] = []
    named: List[str] = []
    if args.get("path"):
        found.append((str(args["path"]), None))
    text = args.get("patch")
    if tool_name == "patch" and str(args.get("mode") or "") == "patch" and isinstance(text, str):
        found += [(m.group(1).strip(), None) for m in _ADD_RE.finditer(text)]
        found += [(m.group(1).strip(), None) for m in _UPDATE_RE.finditer(text)]
        found += [(m.group(2).strip(), m.group(1).strip()) for m in _MOVE_RE.finditer(text)]
        named += [m.group(1).strip() for m in _DELETE_RE.finditer(text)]
    out: List[Tuple[str, Optional[str]]] = []
    seen: List[str] = []
    for path in named:
        resolved = _resolve_written(path, task_id)
        if resolved:
            seen.append(resolved)
    for path, source in found:
        resolved = _resolve_written(path, task_id)
        if not resolved:
            continue
        moved_from = _resolve_written(source, task_id) if source else None
        out.append((resolved, moved_from))
        seen.append(resolved)
        if moved_from:
            seen.append(moved_from)
    return out, ([] if len(seen) == len(set(seen)) else sorted(set(seen)))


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
      * a path that isn't there yet is a new file, tracked once the tool has
        made it;
      * a file we already track stays tracked after the edit.
    In an ordinary chat:
      * writing to a file we track makes it that chat's own: we stop tracking
        it, so the timer can never delete an ordinary chat's work.
    In any chat:
      * a tracked file moved to a path that isn't there yet is tracked at the
        new path with the deadline it had;
      * a patch that names one file in two headers can't be judged header by
        header. In a disappearing chat, if every file it names is the chat's
        own or not there yet, whatever is left afterwards is tracked, no later
        than the earliest deadline among them. Otherwise it tracks nothing,
        and any tracked file it names stops being tracked.
    Stopping only happens when the tool reports success. A write that failed,
    was blocked, cancelled or timed out leaves the file on the timer.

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
    targets, tangled = _write_targets(tool_name, args, task_id)
    if tangled:
        # Can't tell what will end up where. If a disappearing chat's patch
        # names only files that are its own or not there yet, everything left
        # afterwards is its own. Otherwise nothing here is tracked afterwards.
        try:
            ours = [p for p in tangled if os.path.lexists(p) and r.tracks_file(p)]
            others = [p for p in tangled if os.path.lexists(p) and p not in ours]
            if timed and not others:
                cap = r.earliest_deadline(ours)
                steps += [(OURS, p, cap) for p in tangled]
            else:
                steps += [(RELEASE, p, None) for p in ours]
        except Exception:
            logger.warning("disappearing: could not read the ledger for a file write", exc_info=True)
        targets = []
    for path, source in targets:
        exists = os.path.lexists(path)
        try:
            if source is not None:
                if not exists and r.tracks_file(source):
                    steps.append((MOVE, path, source))
            elif not exists:
                r.forget_file(path)  # nothing is there: any row for it is left over
            elif r.tracks_file(path):
                steps.append((TOUCH if timed else RELEASE, path, None))
        except Exception:
            logger.warning("disappearing: could not read the ledger for a file write", exc_info=True)
        # Decided without the ledger, so a busy ledger can't leave a new file untracked.
        if source is None and not exists and timed:
            steps.append((NEW, path, None))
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
    for what, path, source in steps:
        try:
            r = _get()
            if what == RELEASE:
                if status == "ok":
                    r.forget_file(path, written_only=True)
                else:
                    # Failed, blocked, cancelled or timed out: still ours unless it changed anyway.
                    r.tracks_file(path)
                continue
            if not os.path.isfile(path) or os.path.islink(path):
                continue
            if what == NEW:
                r.track_file(platform, chat_id, path)
            elif what == OURS:
                r.track_file(platform, chat_id, path, not_after=source)
            elif what == TOUCH:
                r.touch_file(path, platform, chat_id)
            elif what == MOVE and not os.path.lexists(source):
                r.move_file(source, path, platform, chat_id)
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
