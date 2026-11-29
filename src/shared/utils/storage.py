"""Disk guards shared by native launchers and offline artifact preparation."""
import math
from pathlib import Path
import shutil

GIB = 1024 ** 3


def reserve_bytes(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Free-space reserves must be finite and greater than zero")
    return int(value * GIB)


def storage_root(path):
    """Require an existing destination; never create a missing external mount."""
    path = Path(path).expanduser().absolute()
    if not path.is_dir():
        raise ValueError(f"Storage root must already exist on the mounted disk: {path}")
    if path.parts[1:2] == ("Volumes",):
        volume = Path(*path.parts[:3])
        if not volume.is_mount():
            raise ValueError(f"External volume is not mounted: {volume}")
    return path.resolve()


def require_space(path, reserve, required=0):
    path = Path(path).absolute()
    if path.parts[1:2] == ("Volumes",) and not Path(*path.parts[:3]).is_mount():
        raise OSError(f"External volume is unavailable: {Path(*path.parts[:3])}")
    while not path.exists():
        if path.is_symlink():
            raise OSError(f"Storage target is unavailable: {path}")
        path = path.parent
    free = shutil.disk_usage(path).free
    needed = reserve + required
    if free < needed:
        raise OSError(f"Insufficient free space at {path}: {free / GIB:.2f} GiB free; "
                      f"need {needed / GIB:.2f} GiB "
                      f"({reserve / GIB:.2f} GiB reserve plus {required / GIB:.2f} GiB planned writes). "
                      "Free space or select another --storage-root, then resume.")
