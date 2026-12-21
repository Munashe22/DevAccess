"""Record and replay the source responses consumed by the retrieval tools."""

import gzip
import hashlib
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from devaccess.turn_runtime import measure, remaining_timeout

if TYPE_CHECKING:
    from devaccess.tools.catalogue_replay import CatalogueReplay

_ACTIVE: ContextVar["SourceSnapshot | None"] = ContextVar("source_snapshot", default=None)
_VERSION = 1


def _publish_snapshot(
    path: Path,
    raw: bytes,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    lock.touch(exist_ok=False)
    temporary = None
    try:
        if path.exists():
            raise FileExistsError(f"choose a new snapshot path: {path}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(raw)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock.unlink()


class SnapshotMiss(RuntimeError):
    """A replay requested a source response outside the frozen snapshot."""


class SourceSnapshot:
    """Pin the first response per request and make replay independent of the live cache."""

    def __init__(
        self,
        path: Path,
        *,
        replay: bool,
    ) -> None:
        self.path = path
        self.replay = replay
        self._lock = threading.Lock()
        self._hits = 0
        self._misses: set[str] = set()
        self._failures: dict[str, str] = {}
        self._sha256: str | None = None
        self._responses: dict[str, Any] = {}
        self._optional_tools: dict[str, bool] = {}
        self._catalogue: CatalogueReplay | None = None
        if replay:
            self._load()
        elif path.exists():
            raise FileExistsError(f"choose a new snapshot path: {path}")

    def _load(self) -> None:
        from devaccess.tools.catalogue_replay import CATALOGUE_VERSION, CatalogueReplay

        raw = self.path.read_bytes()
        payload = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
        try:
            self._optional_tools = payload.get("optional_tools", {})
            if not isinstance(self._optional_tools, dict):
                raise ValueError("invalid optional tools")
            if payload["version"] == CATALOGUE_VERSION:
                self._catalogue = CatalogueReplay(payload)
            elif payload["version"] == _VERSION and isinstance(payload.get("responses"), dict):
                self._responses = payload["responses"]
            else:
                raise ValueError("unsupported snapshot format")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{self.path} is not a DevAccess source snapshot") from exc
        self._sha256 = hashlib.sha256(raw).hexdigest()

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Use this snapshot for retrieval in the current execution context."""
        token = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(token)

    def response(
        self,
        source: str,
        url: str,
        params: dict[str, Any] | None,
        fetch: Callable[[], Any],
    ) -> Any:
        """Read a pinned response or capture the first body seen by the live tool."""
        key = json.dumps([source, url, params or {}], sort_keys=True, ensure_ascii=False)
        if self._catalogue is not None:
            try:
                body = self._catalogue.response(source, url, params or {})
            except SnapshotMiss:
                with self._lock:
                    self._misses.add(key)
                raise
            with self._lock:
                self._hits += 1
            return body
        with self._lock:
            if key in self._responses:
                self._hits += 1
                return deepcopy(self._responses[key])
            if self.replay:
                self._misses.add(key)
                raise SnapshotMiss(f"no frozen response for {key}")
            try:
                body = fetch()
            except Exception as exc:
                self._failures[key] = type(exc).__name__
                raise
            self._responses[key] = deepcopy(body)
            self._failures.pop(key, None)
            return body

    def tool_enabled(
        self,
        name: str,
        live_default: bool,
    ) -> bool:
        """Pin optional tool availability without storing its credentials."""
        with self._lock:
            if self.replay:
                return self._optional_tools.get(name, False if self._catalogue else live_default)
            return self._optional_tools.setdefault(name, live_default)

    def finish(self) -> dict[str, Any]:
        """Save a complete capture and return request coverage for the run report."""
        if self._sha256 is None and not self.replay and not self._failures and self._responses:
            payload = {
                "version": _VERSION,
                "recorded_at_utc": datetime.now(UTC).isoformat(),
                "responses": self._responses,
                "optional_tools": self._optional_tools,
            }
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            _publish_snapshot(self.path, raw)
            self._sha256 = hashlib.sha256(raw).hexdigest()
        report = {
            "mode": "replay" if self.replay else "record",
            "path": str(self.path),
            "sha256": self._sha256,
            "responses": len(self._responses),
            "hits": self._hits,
            "misses": [json.loads(key) for key in sorted(self._misses)],
            "uncaptured": [
                {"request": json.loads(key), "error": error}
                for key, error in sorted(self._failures.items())
            ],
            "complete": self._sha256 is not None and not self._misses,
        }
        if self._catalogue is not None:
            report["catalogue"] = self._catalogue.coverage
        return report


def source_response(
    source: str,
    url: str,
    params: dict[str, Any] | None,
    fetch: Callable[[], Any],
) -> Any:
    """Read a source using its normal cache unless a snapshot is active."""
    snapshot = _ACTIVE.get()
    with measure("source_fetch_s"):
        remaining_timeout(float("inf"))
        return snapshot.response(source, url, params, fetch) if snapshot else fetch()


def source_tool_enabled(
    name: str,
    live_default: bool,
) -> bool:
    """Use the snapshot's tool configuration when one is active."""
    snapshot = _ACTIVE.get()
    return snapshot.tool_enabled(name, live_default) if snapshot else live_default
