"""Copy gallery originals and their optional prompt sidecars."""

import os
import shutil
from itertools import count
from pathlib import Path


def _copy_exclusive(source: Path, target: Path) -> None:
    with source.open("rb") as original:
        destination = target.open("xb")
        try:
            with destination:
                shutil.copyfileobj(original, destination)
            stat = os.fstat(original.fileno())
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        except OSError:
            target.unlink(missing_ok=True)
            raise


def copy_image(source: Path, folder: Path) -> str:
    """Reserve new filenames without replacing existing files."""
    sidecar = source.with_suffix(".txt")
    has_sidecar = sidecar.is_file()
    for number in count(1):
        name = source.name if number == 1 else f"{source.stem} ({number}){source.suffix}"
        target = folder / name
        target_sidecar = target.with_suffix(".txt")
        if target.exists() or target_sidecar.exists():
            continue
        copied_sidecar = False
        try:
            if has_sidecar:
                _copy_exclusive(sidecar, target_sidecar)
                copied_sidecar = True
            _copy_exclusive(source, target)
        except FileExistsError:
            if copied_sidecar:
                target_sidecar.unlink()
            continue
        except OSError:
            if copied_sidecar:
                target_sidecar.unlink()
            raise
        return name
