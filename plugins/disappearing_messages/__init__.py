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
# tool call -> (platform, chat_id, [(path, moved_from)]) between the two tool hooks
_pending_writes: Dict[str, Tuple[str, str, List[Tuple[str, Optional[str]]]]] = {}
_pending_lock = threading.Lock()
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
_MOVE_RE = re.compile(r"^\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)$", re.MULTILINE)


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


def _write_targets(args: Dict[str, Any], task_id: str) -> List[Tuple[str, Optional[str]]]:
    """(path, moved_from) for each file this call may create."""
    found: List[Tuple[str, Optional[str]]] = []
    if args.get("path"):
        found.append((str(args["path"]), None))
    text = args.get("patch")
    if str(args.get("mode") or "") == "patch" and isinstance(text, str):
        found += [(m.group(1).strip(), None) for m in _ADD_RE.finditer(text)]
        found += [(m.group(2).strip(), m.group(1).strip()) for m in _MOVE_RE.finditer(text)]
    out: List[Tuple[str, Optional[str]]] = []
    for path, source in found:
        resolved = _resolve_written(path, task_id)
        if resolved:
            out.append((resolved, _resolve_written(source, task_id) if source else None))
    return out


def _write_key(session_id: str, tool_call_id: str, tool_name: str) -> str:
    return tool_call_id or f"{session_id}:{tool_name}"


def _note_file_write(tool_name: str, args: Dict[str, Any], session_id: str,
                     task_id: str, tool_call_id: str) -> None:
    """Before a file tool runs: remember the files it is about to create.

    Only a file that isn't there yet (or was moved from one we track) is ours
    to delete later. A file that existed before the chat touched it is never
    tracked, so the timer can't delete an agent's own files.
    """
    r = _get()
    owner = r.session_chat(session_id)
    if not owner or owner[0] not in SUPPORTED_PLATFORMS or not r.is_disappearing(*owner):
        return
    fresh: List[Tuple[str, Optional[str]]] = []
    for path, source in _write_targets(args, task_id):
        if source is not None:
            if r.tracks_file(source):
                fresh.append((path, source))
        elif not os.path.lexists(path):
            fresh.append((path, None))
    if not fresh:
        return
    with _pending_lock:
        while len(_pending_writes) >= MAX_PENDING_WRITES:
            _pending_writes.pop(next(iter(_pending_writes)))
        _pending_writes[_write_key(session_id, tool_call_id, tool_name)] = (owner[0], owner[1], fresh)


def _on_post_tool_call(tool_name: str = "", session_id: str = "", tool_call_id: str = "", **_: Any):
    if tool_name not in FILE_WRITE_TOOLS:
        return None
    with _pending_lock:
        pending = _pending_writes.pop(_write_key(session_id, tool_call_id, tool_name), None)
    if not pending:
        return None
    platform, chat_id, paths = pending
    for path, source in paths:
        try:
            if os.path.isfile(path):
                _get().track_file(platform, chat_id, path, follows=source)
        except Exception:
            logger.warning("disappearing: could not put a written file on the timer", exc_info=True)
    return None


def _on_pre_tool_call(tool_name: str = "", args: Optional[Dict[str, Any]] = None,
                      session_id: str = "", task_id: str = "", tool_call_id: str = "", **_: Any):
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
