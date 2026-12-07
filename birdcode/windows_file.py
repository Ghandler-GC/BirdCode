"""Native Windows file handles and metadata-preserving replacement."""

from __future__ import annotations

import os
from pathlib import Path


def _libraries():
    import ctypes
    load = getattr(ctypes, "WinDLL")
    return ctypes, load("kernel32", use_last_error=True), load("advapi32", use_last_error=True)


def open_shared_file(path: Path, *, exclusive: bool, create: bool) -> int:
    """Keep sharing-delete enabled so our locked handle does not block replacement."""
    from ctypes import wintypes
    import msvcrt

    ctypes, kernel, _ = _libraries()
    function = kernel.CreateFileW
    function.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                         ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    function.restype = wintypes.HANDLE
    handle = function(str(path), 0xC0000000 if exclusive else 0x80000000,
                      1 | 2 | 4, None, 1 if create else 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())
    try:
        flags = (os.O_RDWR if exclusive else os.O_RDONLY) | getattr(os, "O_BINARY") | getattr(os, "O_NOINHERIT")
        return getattr(msvcrt, "open_osfhandle")(handle, flags)
    except BaseException:
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle(handle)
        raise


def copy_dacl(source: Path, destination: Path) -> None:
    """Apply the source access list before writing private content to staging."""
    from ctypes import wintypes

    ctypes, _, security = _libraries()
    get = security.GetFileSecurityW
    get.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p,
                    wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    get.restype = wintypes.BOOL
    needed = wintypes.DWORD()
    get(str(source), 4, None, 0, ctypes.byref(needed))
    if not needed.value:
        raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())
    descriptor = ctypes.create_string_buffer(needed.value)
    if not get(str(source), 4, descriptor, needed.value, ctypes.byref(needed)):
        raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())
    set_security = security.SetFileSecurityW
    set_security.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p]
    set_security.restype = wintypes.BOOL
    # Stop the staging parent's inheritance from widening the copied ACL.
    if not set_security(str(destination), 4 | 0x80000000, descriptor):
        raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())


def replace_file(source: Path, destination: Path) -> None:
    """Rename on the same volume; never truncate the original on failure."""
    from ctypes import wintypes

    ctypes, kernel, _ = _libraries()
    # Unlike ReplaceFileW's metadata-merging sequence, this does not remove
    # the destination first on certain failure paths. DACLs were copied to
    # the private staged file before writing its content.
    function = kernel.MoveFileExW
    function.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
    function.restype = wintypes.BOOL
    if not function(str(source), str(destination), 1 | 8):  # REPLACE_EXISTING / WRITE_THROUGH
        raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())
