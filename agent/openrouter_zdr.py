"""Zero-data-retention floor for OpenRouter requests.

``provider_routing.zdr: true`` in config.yaml is a privacy floor, not a
routing preference. It is applied where a request body is finalised, so it
holds for every agent however it was constructed, for auxiliary calls
(compaction, vision, titles), and after per-turn ``extra_body`` overrides.
OpenRouter only tightens on ``provider.zdr``: a request can add zero data
retention to the account setting and can never loosen it.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

_TRUE = {"true", "yes", "on", "1"}
_FALSE = {"false", "no", "off", "0", ""}
_warned: set = set()
# Last value read from a config that parsed. Used when the file is present
# but unreadable (mid-write, bad YAML) so a transient read cannot lift the floor.
_last_known: Optional[bool] = None
_ZDR_LINE = re.compile(r"^[ \t]+zdr[ \t]*:[ \t]*([^#\n]*)", re.MULTILINE)


def _scan_unparsed(path) -> bool:
    """Best-effort read of the key from a file that would not parse."""
    try:
        match = _ZDR_LINE.search(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return False
    return coerce_zdr(match.group(1).strip().strip("'\"")) if match else False


def coerce_zdr(value: Any) -> bool:
    """Read a config value as a boolean.

    An unrecognised value turns the floor ON: a typo in a privacy setting
    must not silently disable it.
    """
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    if text not in _warned:
        _warned.add(text)
        logger.warning(
            "provider_routing.zdr has unrecognised value %r; treating it as true", value
        )
    return True


def config_requires_zdr() -> bool:
    """True when config.yaml sets ``provider_routing.zdr``."""
    global _last_known
    try:
        from hermes_cli.config import get_config_path, read_raw_config

        raw = read_raw_config()
        if not raw:
            # read_raw_config returns {} for a missing file and for one that
            # failed to parse. Only a missing or empty file means "not set".
            path = get_config_path()
            try:
                unreadable = path.stat().st_size > 0
            except OSError:
                unreadable = False
            if unreadable:
                if _last_known is None:
                    return _scan_unparsed(path)
                return _last_known
            _last_known = False
            return False
        routing = raw.get("provider_routing") or {}
        value = coerce_zdr(routing.get("zdr")) if isinstance(routing, dict) else False
        _last_known = value
        return value
    except Exception as exc:
        logger.warning("provider_routing.zdr lookup failed, keeping last value: %s", exc)
        return bool(_last_known)


def is_openrouter_base_url(base_url: Any) -> bool:
    try:
        from utils import base_url_host_matches

        return bool(base_url) and base_url_host_matches(str(base_url), "openrouter.ai")
    except Exception:
        return "openrouter.ai" in str(base_url or "").lower()


def apply_zdr_floor(
    api_kwargs: dict,
    *,
    base_url: Any = None,
    is_openrouter: Optional[bool] = None,
    required: Optional[bool] = None,
) -> dict:
    """Set ``extra_body.provider.zdr = True`` on an OpenRouter request.

    Mutates and returns ``api_kwargs``. A no-op off OpenRouter or when the
    floor is not required. An existing ``provider`` object is kept and only
    gains the ``zdr`` key.
    """
    if is_openrouter is None:
        is_openrouter = is_openrouter_base_url(base_url)
    if not is_openrouter:
        return api_kwargs
    if required is None:
        required = config_requires_zdr()
    if not required:
        return api_kwargs
    extra_body = api_kwargs.get("extra_body")
    extra_body = dict(extra_body) if isinstance(extra_body, dict) else {}
    provider = extra_body.get("provider")
    provider = dict(provider) if isinstance(provider, dict) else {}
    provider["zdr"] = True
    extra_body["provider"] = provider
    api_kwargs["extra_body"] = extra_body
    return api_kwargs
