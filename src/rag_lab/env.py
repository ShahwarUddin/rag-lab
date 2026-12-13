"""Access to API keys from the environment or a local ``.env`` file."""

from __future__ import annotations

import os

from dotenv import find_dotenv, load_dotenv


class MissingAPIKeyError(RuntimeError):
    """Raised when a component needs an API key that is not configured."""


def get_api_key(name: str) -> str | None:
    """Return the key ``name`` from the environment, falling back to ``.env``.

    ``.env`` is looked up from the current working directory upwards. Real
    environment variables win over ``.env``; empty values count as missing.
    """
    load_dotenv(find_dotenv(usecwd=True), override=False)
    value = os.environ.get(name, "").strip()
    return value or None


def require_api_key(name: str) -> str:
    """Like :func:`get_api_key` but raise :class:`MissingAPIKeyError` when absent."""
    value = get_api_key(name)
    if value is None:
        raise MissingAPIKeyError(f"{name} is not set (environment or .env)")
    return value
