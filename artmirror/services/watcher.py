"""Watch registered directories and reconcile the index periodically.

The scan coordinator serializes writes from the watcher and manual scans.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from time import monotonic

from sqlmodel import Session

from ..database import get_engine
from . import scanner, scan_tasks

logger = logging.getLogger(__name__)
SYNC_INTERVAL = 30.0
FALLBACK_INTERVAL = 3.0
_version = 0
_auto_version = 0
_ver_lock = threading.Lock()
_stop_event = threading.Event()
_thread: threading.Thread | None = None


def get_version() -> int:
    """读取当前同步版本号。"""
    with _ver_lock:
        return _version


def get_sync_state() -> dict[str, int]:
    """返回总版本与自动刷新版本，供图库区分后台新增图片。"""
    with _ver_lock:
        return {"version": _version, "auto_version": _auto_version}


def bump() -> None:
    """主动操作或非新增扫描变更：递增版本并触发自动刷新。"""
    global _version, _auto_version
    with _ver_lock:
        _version += 1
        _auto_version += 1


def _bump() -> None:
    """定时扫描新增图片：只递增总版本，等待图库用户点击。"""
    global _version
    with _ver_lock:
        _version += 1


def _roots() -> tuple[Path, ...]:
    with Session(get_engine()) as session:
        return tuple(scanner.get_scan_roots(session))


def _relevant_change(change, name: str) -> bool:
    path = Path(name)
    return (
        path.suffix.lower() in scanner.IMAGE_EXTS | {".txt"}
        or (change.name == "added" and path.is_dir())
        or change.name == "deleted"
    )


def _watch_roots(roots: tuple[Path, ...]) -> None:
    from watchfiles import watch

    paths = [str(root) for root in roots if root.is_dir()]
    if not paths:
        _stop_event.wait(FALLBACK_INTERVAL)
        return

    next_reconcile = monotonic() + SYNC_INTERVAL
    pending = False
    for changes in watch(
        *paths, watch_filter=_relevant_change, debounce=500, step=200,
        stop_event=_stop_event, rust_timeout=1500, yield_on_timeout=True,
    ):
        if _stop_event.is_set() or _roots() != roots:
            return
        now = monotonic()
        pending = pending or bool(changes) or now >= next_reconcile
        if pending and scan_tasks.request_scan(list(roots), source="watcher", reparse_missing=True):
            pending = False
            next_reconcile = now + SYNC_INTERVAL


def _loop() -> None:
    """Start with a scan, then watch for events from image and sidecar files."""
    while not _stop_event.is_set():
        try:
            roots = _roots()
            scan_tasks.request_scan(list(roots), source="watcher", reparse_missing=True)
            _watch_roots(roots)
        except (ImportError, OSError, RuntimeError) as exc:
            logger.debug("Using polling for gallery sync: %s", exc)
            _stop_event.wait(FALLBACK_INTERVAL)
        except Exception:
            logger.exception("Gallery sync failed")
            _stop_event.wait(FALLBACK_INTERVAL)


def start() -> None:
    """启动后台同步线程（幂等）。"""
    global _thread
    if _thread and _thread.is_alive():
        return
    _stop_event.clear()
    _thread = threading.Thread(target=_loop, daemon=True, name="am-sync")
    _thread.start()


def stop() -> None:
    """停止后台同步线程。"""
    global _thread
    _stop_event.set()
    if _thread:
        _thread.join(timeout=2)
    _thread = None
