"""A human's reply to one of this bot's messages stands in for an @mention."""
from __future__ import annotations

from typing import Any


class DiscordReplyMentionMixin:
    _client: Any
    _extra_or_env_flag: Any

    def _discord_reply_counts_as_mention(self) -> bool:
        """Return whether a human's reply to this bot passes the mention gate.

        When ``True`` (default), a person who replies to one of this bot's
        messages is treated as addressing it, even when the reply's @ping is
        switched off. When ``False``, only an explicit @mention counts.

        Config: ``discord.reply_counts_as_mention`` (or env
        ``DISCORD_REPLY_COUNTS_AS_MENTION``).
        """
        return self._extra_or_env_flag(
            "reply_counts_as_mention", "DISCORD_REPLY_COUNTS_AS_MENTION", "true", truthy=False,
        )

    def _is_human_reply_to_self(self, message: Any) -> bool:
        """Return True when a human replies to a message this bot wrote.

        Used by the require-mention gates only (``_handle_message`` and
        ``_dispatch_recovered_message``, which must agree). It never applies
        to bot (or webhook) authors: agents send their answers as Discord
        replies, so counting a bot's reply as a mention would let two agents
        answer each other without end. Bot admission keeps its own rules
        (``DISCORD_ALLOW_BOTS``, ``bots_require_inline_mention``).

        The replied-to author is read from data already on the message
        (``reference.resolved``, then ``reference.cached_message``). A deleted
        or unresolved reference is not fetched; it counts as not a reply to us.
        """
        import discord

        if not self._discord_reply_counts_as_mention():
            return False
        if not self._client or not self._client.user:
            return False
        author = getattr(message, "author", None)
        if author is None or getattr(author, "bot", False):
            return False
        if getattr(message, "type", None) != discord.MessageType.reply:
            return False
        reference = getattr(message, "reference", None)
        if reference is None:
            return False
        self_id = getattr(self._client.user, "id", None)
        if self_id is None:
            return False
        for attr in ("resolved", "cached_message"):
            # DeletedReferencedMessage has no ``author``; skip to the cache.
            target_author = getattr(getattr(reference, attr, None), "author", None)
            if target_author is not None:
                return getattr(target_author, "id", None) == self_id
        return False
