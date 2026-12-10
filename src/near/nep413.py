"""NEP-413 off-chain message signing.

Signs human-readable messages (login flows, ownership proofs) with a NEAR
key, domain-separated from transactions by the NEP-413 tag so a signed
message can never be replayed as a transaction.

Spec: https://github.com/near/NEPs/blob/master/neps/nep-0413.md
"""

from __future__ import annotations

import base64 as b64
import binascii
import hashlib
import os
import time

import base58
from pydantic import BaseModel

from .errors import InvalidKeyError
from .keys import ED25519_PREFIX, ML_DSA_65_PREFIX, KeyType, PublicKey, Signer
from .wire import NEP413_MESSAGE_TAG, Nep413Payload

__all__ = ["SignedMessage", "generate_nonce", "nep413_hash", "sign_message", "verify_message"]

_MAX_CLOCK_SKEW_MS = 30_000
_SIGNATURE_SPECS: dict[KeyType, tuple[str, int, int]] = {
    # key_type -> (curve_prefix, raw_signature_length, max_base58_chars)
    KeyType.ED25519: (ED25519_PREFIX, 64, 88),
    KeyType.ML_DSA_65: (ML_DSA_65_PREFIX, 3309, 4519),
}


class SignedMessage(BaseModel):
    """A NEP-413 signed message (signature is standard base64)."""

    account_id: str
    public_key: str
    signature: str


def nep413_hash(
    message: str,
    recipient: str,
    nonce: bytes,
    callback_url: str | None = None,
) -> bytes:
    """SHA-256 of the NEP-413 tag + borsh payload — the bytes that get signed."""
    if len(nonce) != 32:
        raise ValueError(f"NEP-413 nonce must be exactly 32 bytes, got {len(nonce)}")
    payload = Nep413Payload(
        message=message, nonce=nonce, recipient=recipient, callback_url=callback_url
    )
    tag = NEP413_MESSAGE_TAG.to_bytes(4, "little")
    return hashlib.sha256(tag + payload.to_borsh()).digest()


def generate_nonce() -> bytes:
    """A 32-byte nonce: 8 bytes big-endian ms timestamp + 24 random bytes.

    The embedded timestamp is a near-kit convention that lets
    :func:`verify_message` check expiry; NEP-413 itself treats nonces as
    opaque.
    """
    timestamp = int(time.time() * 1000).to_bytes(8, "big")
    return timestamp + os.urandom(24)


def sign_message(
    signer: Signer,
    message: str,
    recipient: str,
    nonce: bytes | None = None,
    callback_url: str | None = None,
) -> SignedMessage:
    """Sign a NEP-413 message with ``signer`` (ed25519 or ml-dsa-65 key)."""
    if signer.public_key.key_type not in _SIGNATURE_SPECS:
        raise InvalidKeyError("NEP-413 signing requires an ed25519 or ml-dsa-65 key")
    nonce = nonce if nonce is not None else generate_nonce()
    digest = nep413_hash(message, recipient, nonce, callback_url)
    return SignedMessage(
        account_id=signer.account_id,
        public_key=str(signer.public_key),
        signature=b64.b64encode(signer.sign(digest)).decode(),
    )


def _decode_b58_signature(encoded: str, expected_len: int, max_b58_len: int) -> bytes | None:
    if not encoded or len(encoded) > max_b58_len:
        return None
    try:
        decoded = base58.b58decode(encoded)
    except ValueError:
        return None
    return decoded if len(decoded) == expected_len else None


def _decode_signature(signature: str, key_type: KeyType) -> bytes | None:
    spec = _SIGNATURE_SPECS.get(key_type)
    if spec is None or not signature or any(ch.isspace() for ch in signature):
        return None
    prefix, expected_len, max_b58_len = spec

    if ":" in signature:
        if not signature.startswith(prefix):
            return None
        return _decode_b58_signature(signature[len(prefix) :], expected_len, max_b58_len)

    try:
        decoded = b64.b64decode(signature, validate=True)
    except (binascii.Error, ValueError):
        decoded = None
    if decoded is not None and len(decoded) == expected_len:
        return decoded

    return _decode_b58_signature(signature, expected_len, max_b58_len)


def verify_message(
    signed: SignedMessage,
    message: str,
    recipient: str,
    nonce: bytes,
    callback_url: str | None = None,
    *,
    max_age_ms: int | None = 5 * 60 * 1000,
) -> bool:
    """Verify a NEP-413 signature (and, by default, the timestamp-nonce expiry).

    Accepts standard base64 signatures as well as curve-prefixed or unprefixed
    base58 signatures for both Ed25519 and ML-DSA-65 keys. Pass
    ``max_age_ms=None`` for custom nonce schemes; you are then responsible for
    nonce/replay validation. Note this checks the signature only — to also prove
    the key belongs to the account on chain, check
    ``near.access_key(signed.account_id, signed.public_key)`` is FullAccess.
    """
    if max_age_ms is not None and len(nonce) == 32:
        timestamp = int.from_bytes(nonce[:8], "big")
        age = time.time() * 1000 - timestamp
        if age > max_age_ms or age < -_MAX_CLOCK_SKEW_MS:
            return False
    try:
        public_key = PublicKey.parse(signed.public_key)
        signature = _decode_signature(signed.signature, public_key.key_type)
        if signature is None:
            return False
        digest = nep413_hash(message, recipient, nonce, callback_url)
        return public_key.verify(signature, digest)
    except (InvalidKeyError, ValueError):
        return False
