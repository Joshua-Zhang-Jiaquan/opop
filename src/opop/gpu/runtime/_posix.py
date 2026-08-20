from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path


def has_file_capabilities(path: Path) -> bool:
    libc = ctypes.CDLL(None, use_errno=True)
    size = libc.getxattr(os.fsencode(path), b"security.capability", None, 0)
    if size >= 0:
        return size > 0
    error_number = ctypes.get_errno()
    if error_number in (errno.ENODATA, errno.ENOTSUP):
        return False
    raise OSError(error_number, os.strerror(error_number), path)
