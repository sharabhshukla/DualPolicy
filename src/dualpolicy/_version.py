"""Version lookup. The single source of truth is ``version`` in pyproject.toml."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("dualpolicy")
except PackageNotFoundError:  # running from an uninstalled source tree
    __version__ = "0+unknown"
