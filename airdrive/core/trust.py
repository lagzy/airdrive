"""Fail-closed local-file trust checks for user-installed CLIs.

On macOS and Linux the providers check file ownership and mode with ``stat``.
Windows has no ``os.getuid``; this module is the Win32 equivalent using only
ctypes and advapi32 (no third-party package).

A CLI is trusted only when:

- its owner SID is the current user, Local System (``S-1-5-18``) or the built-in
  Administrators group (``S-1-5-32-544``), never Everyone or a foreign account;
- the security descriptor has a real DACL (a NULL DACL grants everyone full
  access, so it fails closed);
- every allow ACE that grants write, delete, ``WRITE_DAC``, ``WRITE_OWNER`` or
  generic/maximum access names one of those trusted principals; deny and
  non-access (audit, label) ACEs are ignored; an ACE type whose semantics are
  unknown fails closed.

The pure decision helpers keep the policy testable without touching a real
security descriptor; ``safe_owner`` is the Windows implementation of the
providers' executable-trust predicate.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Iterable

_TOKEN_QUERY = 0x0008
_TOKEN_USER = 1
_SE_FILE_OBJECT = 1
_OWNER_SECURITY_INFORMATION = 0x1
_DACL_SECURITY_INFORMATION = 0x4
_ACL_SIZE_INFORMATION = 2

# Local System and the built-in Administrators group.
TRUSTED_SIDS = frozenset(
    {
        "S-1-5-18",  # Local System
        "S-1-5-32-544",  # Built-in Administrators
    }
)
# Placeholder SID in inherited ACEs: the effective trustee is the object's owner.
CREATOR_OWNER_SID = "S-1-3-4"

# Rights that can modify a file, its DACL/owner, or replace a child in a
# directory. Generic and maximum-allowed bits are treated as write access.
WRITE_MASK = (
    0x00000002  # FILE_WRITE_DATA / FILE_ADD_FILE
    | 0x00000004  # FILE_APPEND_DATA / FILE_ADD_SUBDIRECTORY
    | 0x00000010  # FILE_WRITE_EA
    | 0x00000040  # FILE_DELETE_CHILD
    | 0x00000100  # FILE_WRITE_ATTRIBUTES
    | 0x00010000  # DELETE
    | 0x00040000  # WRITE_DAC
    | 0x00080000  # WRITE_OWNER
    | 0x02000000  # MAXIMUM_ALLOWED
    | 0x10000000  # GENERIC_ALL
    | 0x40000000  # GENERIC_WRITE
)

ALLOW_ACE_TYPES = frozenset({0, 5, 9, 11})  # allow, object allow, callback allow, callback object allow
DENY_ACE_TYPES = frozenset({1, 6, 10, 12})
NON_ACCESS_ACE_TYPES = frozenset({2, 7, 13, 15, 17, 18, 19, 20, 21})


class _SidAndAttributes(ctypes.Structure):
    _fields_ = [("sid", ctypes.c_void_p), ("attributes", ctypes.c_uint32)]


class _TokenUser(ctypes.Structure):
    _fields_ = [("user", _SidAndAttributes)]


class _AclSizeInformation(ctypes.Structure):
    _fields_ = [
        ("ace_count", ctypes.c_uint32),
        ("acl_bytes_in_use", ctypes.c_uint32),
        ("acl_bytes_free", ctypes.c_uint32),
    ]


def is_trusted_principal(sid: str | None, user_sid: str | None) -> bool:
    """True for the current user, Local System or Administrators."""
    if not sid:
        return False
    return sid in TRUSTED_SIDS or (bool(user_sid) and sid == user_sid)


def _ace_principal_trusted(principal: str | None, owner_sid: str | None, user_sid: str | None) -> bool:
    # An ACE whose trustee is CREATOR OWNER grants its rights to the object's
    # owner; the owner itself was already checked against the trusted set.
    if principal == CREATOR_OWNER_SID:
        return is_trusted_principal(owner_sid, user_sid)
    return is_trusted_principal(principal, user_sid)


def acl_trusted(
    owner_sid: str | None,
    user_sid: str | None,
    has_dacl: bool,
    aces: Iterable[tuple[int, int, str | None]],
) -> bool:
    """Pure policy over a parsed DACL.

    ``aces`` yields ``(ace_type, access_mask, principal_sid)`` in DACL order.
    Fail closed: a missing/NULL DACL, foreign owner, unknown ACE type, or write
    access for any principal other than the current user/SYSTEM/Administrators
    (or CREATOR OWNER, which resolves to the already-trusted owner) rejects
    the path.
    """
    if not is_trusted_principal(owner_sid, user_sid):
        return False
    if not has_dacl:
        return False
    for ace_type, mask, principal in aces:
        if ace_type in DENY_ACE_TYPES or ace_type in NON_ACCESS_ACE_TYPES:
            continue
        if ace_type not in ALLOW_ACE_TYPES:
            return False
        if not (mask & WRITE_MASK):
            continue
        if not _ace_principal_trusted(principal, owner_sid, user_sid):
            return False
    return True


def ace_sid_offset(ace_type: int, object_flags: int = 0) -> int:
    """Offset of SidStart inside an allow ACE: 8 for a plain ACE; object ACEs
    have flags and optional object/inherited GUIDs before the SID."""
    if ace_type in (5, 11):
        return 12 + (16 if object_flags & 1 else 0) + (16 if object_flags & 2 else 0)
    return 8


def _ace_sid_offset(ace_address: int, ace_type: int) -> int:
    object_flags = ctypes.c_uint32.from_address(ace_address + 8).value if ace_type in (5, 11) else 0
    return ace_sid_offset(ace_type, object_flags)


def _apis():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.OpenProcessToken.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    kernel32.OpenProcessToken.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    advapi32.GetTokenInformation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    advapi32.GetTokenInformation.restype = ctypes.c_int
    advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.ConvertSidToStringSidW.restype = ctypes.c_int
    advapi32.GetNamedSecurityInfoW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = ctypes.c_uint32
    advapi32.GetAclInformation.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
    advapi32.GetAclInformation.restype = ctypes.c_int
    advapi32.GetAce.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.GetAce.restype = ctypes.c_int
    return kernel32, advapi32


def _sid_string(advapi32, kernel32, sid: ctypes.c_void_p) -> str:
    rendered = ctypes.c_void_p()
    if not advapi32.ConvertSidToStringSidW(sid, ctypes.byref(rendered)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.wstring_at(rendered.value)
    finally:
        kernel32.LocalFree(rendered)


def _current_user_sid() -> str:
    kernel32, advapi32 = _apis()
    token = ctypes.c_void_p()
    if not kernel32.OpenProcessToken(kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        needed = ctypes.c_uint32()
        advapi32.GetTokenInformation(token, _TOKEN_USER, None, 0, ctypes.byref(needed))
        if not needed.value:
            raise ctypes.WinError(ctypes.get_last_error())
        data = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(token, _TOKEN_USER, data, needed.value, ctypes.byref(needed)):
            raise ctypes.WinError(ctypes.get_last_error())
        user = ctypes.cast(data, ctypes.POINTER(_TokenUser)).contents
        return _sid_string(advapi32, kernel32, user.user.sid)
    finally:
        kernel32.CloseHandle(token)


def checks_available() -> bool:
    """Whether the native token and SID APIs needed for ACL checks work."""
    try:
        return bool(_current_user_sid())
    except Exception:
        return False


def safe_acl(path: Path) -> bool:
    """True only when trusted owners and principals control path modifications."""
    try:
        kernel32, advapi32 = _apis()
        user_sid = _current_user_sid()
        owner = ctypes.c_void_p()
        dacl = ctypes.c_void_p()
        descriptor = ctypes.c_void_p()
        result = advapi32.GetNamedSecurityInfoW(
            str(path),
            _SE_FILE_OBJECT,
            _OWNER_SECURITY_INFORMATION | _DACL_SECURITY_INFORMATION,
            ctypes.byref(owner),
            None,
            ctypes.byref(dacl),
            None,
            ctypes.byref(descriptor),
        )
        if result:
            raise OSError(result, "GetNamedSecurityInfoW failed", str(path))
        try:
            if not descriptor.value:
                return False
            owner_sid = _sid_string(advapi32, kernel32, owner)
            if not is_trusted_principal(owner_sid, user_sid):
                return False
            # A NULL DACL grants full access to everyone; fail closed.
            if not dacl.value:
                return False
            info = _AclSizeInformation()
            if not advapi32.GetAclInformation(dacl, ctypes.byref(info), ctypes.sizeof(info), _ACL_SIZE_INFORMATION):
                raise ctypes.WinError(ctypes.get_last_error())
            aces: list[tuple[int, int, str | None]] = []
            for index in range(info.ace_count):
                ace = ctypes.c_void_p()
                if not advapi32.GetAce(dacl, index, ctypes.byref(ace)):
                    raise ctypes.WinError(ctypes.get_last_error())
                address = ace.value
                if not address:
                    return False
                ace_type = ctypes.c_ubyte.from_address(address).value
                if ace_type in DENY_ACE_TYPES or ace_type in NON_ACCESS_ACE_TYPES:
                    continue
                if ace_type not in ALLOW_ACE_TYPES:
                    return False  # unknown ACE semantics must not authorize a launch
                mask = ctypes.c_uint32.from_address(address + 4).value
                if not mask & WRITE_MASK:
                    continue
                sid_offset = _ace_sid_offset(address, ace_type)
                principal_sid = _sid_string(advapi32, kernel32, ctypes.c_void_p(address + sid_offset))
                aces.append((ace_type, mask, principal_sid))
            return acl_trusted(owner_sid, user_sid, True, aces)
        finally:
            if descriptor.value:
                kernel32.LocalFree(descriptor)
    except Exception:
        return False


def safe_owner(path: str | Path) -> bool:
    """Windows implementation of the provider's executable trust predicate."""
    if os.name != "nt":
        return False
    return safe_acl(Path(path))
