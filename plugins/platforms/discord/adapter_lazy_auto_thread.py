"""Open a Discord auto-thread on the turn's first visible send, not when the mention arrives.

A mention the agent decides not to answer (``NO_REPLY`` / ``[SILENT]``) must leave the channel as
it was: no thread in the sidebar, no rename, no badge (#245). So ingest only records the starter
message as a pending auto-thread and keys the turn on the id the thread will have
(``message.create_thread`` gives the thread the starter message's id), which is the key in-thread
follow-ups produce. ``_resolve_channel`` creates the thread the first time something is sent to
that id; a title rename that arrives earlier waits for it. A silent turn sends nothing, so none of
it happens.

Creation failure keeps the #20243 contract: one short warning in the parent channel, and the
reply is never posted inline there.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional

from agent.i18n import t

logger = logging.getLogger(__name__)

_MAX_PENDING = 512


@dataclass
class _PendingAutoThread:
    message: Any
    initial_name: str
    task: Optional[asyncio.Task] = None
    thread: Any = None
    failed: bool = False
    rename: Optional[tuple[str, Optional[str]]] = None


class DiscordLazyAutoThreadMixin:
    def _pending_auto_threads(self) -> dict[str, _PendingAutoThread]:
        store = self.__dict__.get("_pending_auto_thread_store")
        if store is None:
            store = self._pending_auto_thread_store = {}
        return store

    def _register_pending_auto_thread(self, message: Any) -> Any:
        """Record *message* as an auto-thread to open on first send; returns a thread stand-in
        (id, name, parent, guild) for the ingest's chat name and topic."""
        initial_name = self._derive_auto_thread_name(message.content or "")
        store = self._pending_auto_threads()
        key = str(message.id)
        store.pop(key, None)
        store[key] = _PendingAutoThread(message=message, initial_name=initial_name)
        while len(store) > _MAX_PENDING:
            del store[next(iter(store))]
        stand_in = SimpleNamespace(
            id=message.id, name=initial_name, parent=message.channel, topic=None,
            guild=getattr(message, "guild", None) or getattr(message.channel, "guild", None),
        )
        return self._stamp_auto_thread_name(stand_in, initial_name)

    def _pending_auto_thread(self, channel_id: Any) -> Optional[_PendingAutoThread]:
        store = self.__dict__.get("_pending_auto_thread_store")
        return store.get(str(channel_id)) if store else None

    def _unopened_auto_thread(self, channel_id: Any) -> Optional[_PendingAutoThread]:
        pending = self._pending_auto_thread(channel_id)
        return pending if pending is not None and pending.thread is None else None

    async def _open_pending_auto_thread(self, pending: _PendingAutoThread) -> Any:
        """The thread for *pending*, created on the first call; concurrent sends share one creation."""
        if pending.thread is not None or pending.failed:
            return pending.thread
        if pending.task is None:
            pending.task = asyncio.ensure_future(self._create_pending_auto_thread(pending))
        # Shielded: a cancelled send must not cancel the creation another send is waiting on.
        return await asyncio.shield(pending.task)

    async def _create_pending_auto_thread(self, pending: _PendingAutoThread) -> Any:
        message = pending.message
        thread = await self._auto_create_thread(message)
        if not thread:
            pending.failed = True
            try:
                await message.channel.send(self.warning_text(
                    t("platform.discord.thread.auto_create_failed"),
                    t("platform.discord.thread.auto_create_failed_generic")))
            except Exception:
                logger.warning("[%s] Failed to notify user of auto-thread failure", self.name, exc_info=True)
            return None
        # The creation's echo MESSAGE_CREATE for the starter (id == thread.id) must not rerun the turn.
        self._dedup.is_duplicate(str(thread.id))
        pending.thread = thread
        await self._threads.mark_async(str(thread.id))
        if pending.rename is not None:
            name, guard = pending.rename
            pending.rename = None
            task = asyncio.ensure_future(self.rename_thread(str(thread.id), name, only_if_current_name=guard))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        return thread

    def _defer_auto_thread_rename(self, thread_id: Any, name: str, guard: Optional[str]) -> bool:
        """Hold a rename for an auto-thread not opened yet; True when held (or dropped after a
        failed creation). A turn that never sends never applies it."""
        pending = self._unopened_auto_thread(thread_id)
        if pending is None:
            return False
        if not pending.failed:
            pending.rename = (name, guard)
        return True
