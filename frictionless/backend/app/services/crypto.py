"""MVP encryption-at-rest for uploaded receipts / sensitive evidence.

Mechanism: Fernet from the ``cryptography`` package. Fernet is an authenticated
encryption scheme (AES-128-CBC + HMAC-SHA256), so it both encrypts and detects
tampering — a safe, standard default for an MVP.

Key handling:
    - The key MUST come from the ``EVIDENCE_ENCRYPTION_KEY`` environment
      variable (optionally via a local, git-ignored ``.env`` file).
    - It is NEVER hard-coded here and NEVER committed.
    - If no key is configured, encryption is reported as unavailable and upload
      endpoints refuse to store anything rather than silently writing plaintext.

This is explicitly MVP-grade. Production would use a managed key service (KMS /
cloud HSM) with key rotation and envelope encryption; see docs/SECURITY.md.
"""
from __future__ import annotations

import os

KEY_ENV_VAR = "EVIDENCE_ENCRYPTION_KEY"
ALGORITHM_LABEL = "Fernet (AES-128-CBC + HMAC-SHA256)"


def _fernet():
    key = os.environ.get(KEY_ENV_VAR)
    if not key:
        return None
    try:
        from cryptography.fernet import Fernet
    except Exception:
        return None
    try:
        return Fernet(key.encode() if isinstance(key, str) else key)
    except Exception:
        return None


def is_configured() -> bool:
    """True only when a valid key is available from the environment."""
    return _fernet() is not None


def generate_key() -> str:
    """Helper to mint a key for a local ``.env`` (never auto-persisted)."""
    from cryptography.fernet import Fernet
    return Fernet.generate_key().decode()


def encrypt_bytes(data: bytes) -> bytes:
    f = _fernet()
    if f is None:
        raise RuntimeError(
            f"{KEY_ENV_VAR} is not configured; refusing to store plaintext")
    return f.encrypt(data)


def decrypt_bytes(token: bytes) -> bytes:
    f = _fernet()
    if f is None:
        raise RuntimeError(f"{KEY_ENV_VAR} is not configured")
    return f.decrypt(token)
