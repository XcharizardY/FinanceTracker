"""Local app-lock authentication and at-rest file encryption helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass
from typing import Any

ENCRYPTED_HEADER = b"FTENC1\n"
SCRYPT_N = 65536
SCRYPT_R = 8
SCRYPT_P = 1
MIN_PASSWORD_LENGTH = 8


@dataclass
class SecurityConfigResult:
    """Outcome of loading security.json, including corrupt-file details."""

    config: dict[str, Any]
    error: str | None = None
    source_path: str = ""


def is_encryption_available() -> bool:
    """Return True when the ``cryptography`` package is importable."""
    try:
        from cryptography.fernet import Fernet  # noqa: F401

        return True
    except ImportError:
        return False


def security_config_path(path: str | None = None) -> str:
    """Resolve the active ``security.json`` path beside ``settings.json``."""
    if path is not None:
        return path
    import models

    return os.path.join(
        os.path.dirname(os.path.abspath(models.SETTINGS_PATH)),
        "security.json",
    )


def _derive_scrypt(
    password: str,
    salt: bytes,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
) -> bytes:
    """Derive a 32-byte key from ``password`` and ``salt`` using scrypt."""
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        dklen=32,
        # OpenSSL defaults to a 32 MiB cap; N=65536, r=8 needs about 64 MiB.
        maxmem=128 * 1024 * 1024,
    )


def _derive_fernet_key(
    password: str,
    enc_salt: bytes,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
) -> bytes:
    """Return a URL-safe base64 Fernet key derived from ``password``."""
    raw = _derive_scrypt(password, enc_salt, n=n, r=r, p=p)
    return base64.urlsafe_b64encode(raw)


def load_security_config(path: str | None = None) -> SecurityConfigResult:
    """Load ``security.json`` without raising on missing or corrupt files."""
    target = security_config_path(path)
    if not os.path.exists(target):
        return SecurityConfigResult({}, source_path=target)
    try:
        with open(target, "r", encoding="utf-8-sig") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            raise TypeError("Security config must contain a JSON object.")
        required = {"auth_salt", "auth_hash"}
        if not required.issubset(raw.keys()):
            raise ValueError("Security config is missing required fields.")
        return SecurityConfigResult(raw, source_path=target)
    except Exception as exc:  # noqa: BLE001
        return SecurityConfigResult(
            {},
            error=f"{type(exc).__name__}: {exc}",
            source_path=target,
        )


def is_lock_enabled(path: str | None = None) -> bool:
    """Return True when a valid local app-lock password has been configured."""
    target = security_config_path(path)
    if not os.path.exists(target):
        return False
    res = load_security_config(target)
    return bool(res.config) and res.error is None


def kdf_needs_upgrade(path: str | None = None) -> bool:
    """Return True when the saved App Lock uses weaker scrypt parameters.

    Missing or malformed configs are handled by the normal unlock error path,
    so they are not treated as an upgrade prompt.
    """
    res = load_security_config(path)
    if res.error or not res.config:
        return False
    cfg = res.config
    if str(cfg.get("kdf", "scrypt")).lower() != "scrypt":
        return True
    try:
        n = int(cfg.get("n", SCRYPT_N))
        r = int(cfg.get("r", SCRYPT_R))
        p = int(cfg.get("p", SCRYPT_P))
    except (TypeError, ValueError):
        return False
    return n < SCRYPT_N or r < SCRYPT_R or p < SCRYPT_P


def build_password_config(
    password: str,
    encrypt_at_rest: bool = True,
) -> tuple[dict[str, Any], bytes | None]:
    """Build a new security config and key without writing anything to disk."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password/PIN must be at least {MIN_PASSWORD_LENGTH} characters."
        )
    if encrypt_at_rest and not is_encryption_available():
        raise RuntimeError(
            "The 'cryptography' package is required for file encryption."
        )

    auth_salt = secrets.token_bytes(16)
    enc_salt = secrets.token_bytes(16)
    auth_hash = _derive_scrypt(password, auth_salt)
    fernet_key = (
        _derive_fernet_key(password, enc_salt) if encrypt_at_rest else None
    )

    payload: dict[str, Any] = {
        "version": 1,
        "kdf": "scrypt",
        "n": SCRYPT_N,
        "r": SCRYPT_R,
        "p": SCRYPT_P,
        "auth_salt": base64.b64encode(auth_salt).decode("ascii"),
        "auth_hash": base64.b64encode(auth_hash).decode("ascii"),
        "enc_salt": base64.b64encode(enc_salt).decode("ascii"),
        "encrypt_at_rest": bool(encrypt_at_rest),
    }
    return payload, fernet_key


def _write_json_atomic(target: str, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``target`` with an atomic replace."""
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temp_path = f"{target}.tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(temp_path, target)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def write_security_config(
    config: dict[str, Any], path: str | None = None
) -> None:
    """Atomically persist a security config."""
    _write_json_atomic(security_config_path(path), config)


def setup_password(
    password: str,
    encrypt_at_rest: bool = True,
    path: str | None = None,
) -> tuple[dict[str, Any], bytes | None]:
    """Create or update ``security.json`` and return ``(config, fernet_key)``."""
    payload, fernet_key = build_password_config(password, encrypt_at_rest)
    write_security_config(payload, path)
    return payload, fernet_key


def pending_security_config_path(path: str | None = None) -> str:
    """Return the journal path used while a security change is in progress."""
    return security_config_path(path) + ".pending"


def write_pending_security_config(
    config: dict[str, Any], path: str | None = None
) -> None:
    """Write the pending security journal entry."""
    _write_json_atomic(pending_security_config_path(path), config)


def load_pending_security_config(
    path: str | None = None,
) -> SecurityConfigResult:
    """Load a pending security change, tolerating a missing journal file."""
    target = pending_security_config_path(path)
    if not os.path.exists(target):
        return SecurityConfigResult({}, source_path=target)
    try:
        with open(target, "r", encoding="utf-8-sig") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            raise TypeError("Pending security config must contain a JSON object.")
        required = {"auth_salt", "auth_hash"}
        if not required.issubset(raw.keys()):
            raise ValueError("Pending security config is missing required fields.")
        return SecurityConfigResult(raw, source_path=target)
    except Exception as exc:  # noqa: BLE001
        return SecurityConfigResult(
            {},
            error=f"{type(exc).__name__}: {exc}",
            source_path=target,
        )


def clear_pending_security_config(path: str | None = None) -> None:
    """Remove the pending security journal entry if present."""
    target = pending_security_config_path(path)
    if os.path.exists(target):
        try:
            os.remove(target)
        except OSError:
            # A leftover journal is harmless: the active config wins on the
            # next unlock and the journal is cleared again then.
            pass


def verify_password(
    password: str, path: str | None = None
) -> tuple[bool, bytes | None]:
    """Verify ``password`` against ``security.json`` and derive ``fernet_key``."""
    res = load_security_config(path)
    if res.error or not res.config:
        return False, None

    cfg = res.config
    try:
        n = int(cfg.get("n", SCRYPT_N))
        r = int(cfg.get("r", SCRYPT_R))
        p = int(cfg.get("p", SCRYPT_P))
        auth_salt = base64.b64decode(str(cfg["auth_salt"]))
        expected_hash = base64.b64decode(str(cfg["auth_hash"]))
        candidate_hash = _derive_scrypt(password, auth_salt, n=n, r=r, p=p)
    except Exception:  # noqa: BLE001 - malformed KDF data must not crash startup
        return False, None

    if not hmac.compare_digest(candidate_hash, expected_hash):
        return False, None

    if not cfg.get("encrypt_at_rest", False):
        return True, None

    if not is_encryption_available():
        raise RuntimeError(
            "Your data is encrypted, but the 'cryptography' package is not installed."
        )
    try:
        enc_salt = base64.b64decode(str(cfg["enc_salt"]))
        fernet_key = _derive_fernet_key(password, enc_salt, n=n, r=r, p=p)
    except Exception:  # noqa: BLE001 - treat malformed encryption data as a bad key
        return False, None
    return True, fernet_key


def remove_password_config(path: str | None = None) -> None:
    """Delete ``security.json`` if present."""
    target = security_config_path(path)
    if os.path.exists(target):
        os.remove(target)


def is_encrypted_bytes(raw: bytes) -> bool:
    """Return True if ``raw`` starts with the Finance Tracker encryption header."""
    return raw.startswith(ENCRYPTED_HEADER)


def encrypt_bytes(plaintext: bytes, fernet_key: bytes) -> bytes:
    """Encrypt ``plaintext`` with Fernet and prepend the versioned header."""
    from cryptography.fernet import Fernet

    token = Fernet(fernet_key).encrypt(plaintext)
    return ENCRYPTED_HEADER + token


def decrypt_bytes(raw: bytes, fernet_key: bytes | None) -> bytes:
    """Decrypt ``raw`` if it has the encrypted header; pass plaintext through."""
    if not is_encrypted_bytes(raw):
        return raw
    if fernet_key is None:
        raise PermissionError("File is encrypted. Unlock Finance Tracker first.")
    from cryptography.fernet import Fernet, InvalidToken

    token = raw[len(ENCRYPTED_HEADER) :]
    try:
        return Fernet(fernet_key).decrypt(token)
    except InvalidToken as exc:
        raise ValueError(
            "Could not decrypt file: invalid password or corrupted data."
        ) from exc


def wrap_key(key: bytes, wrapping_key: bytes) -> str:
    """Wrap a Fernet key with another key so an interrupted change stays recoverable."""
    return base64.b64encode(encrypt_bytes(key, wrapping_key)).decode("ascii")


def unwrap_key(token: str, wrapping_key: bytes) -> bytes:
    """Unwrap a key produced by :func:`wrap_key`."""
    return decrypt_bytes(base64.b64decode(token), wrapping_key)


def read_protected_bytes(path: str, fernet_key: bytes | None = None) -> bytes:
    """Read a file from disk and decrypt it when encrypted."""
    with open(path, "rb") as fh:
        raw = fh.read()
    return decrypt_bytes(raw, fernet_key)


def write_protected_bytes(
    path: str, plaintext: bytes, fernet_key: bytes | None = None
) -> None:
    """Atomically write ``plaintext`` (encrypted when ``fernet_key`` is set)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = encrypt_bytes(plaintext, fernet_key) if fernet_key is not None else plaintext
    temp_path = f"{path}.tmp"
    try:
        with open(temp_path, "wb") as fh:
            fh.write(payload)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
