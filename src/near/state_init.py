"""NEP-616 deterministic accounts (``0s``) and NEP-655 universal accounts (``0u``).

- **NEP-616** derives ``"0s" + hex(keccak256(borsh(state_init))[12:])`` (42 chars)
  from a global contract plus seed storage.
- **NEP-655** derives ``"0u" + crockford_b32(sha3_256(raw_state_init))`` (54 chars)
  from an optional global contract, seed storage, and/or initial full-access key
  handles (including key-only accounts and post-quantum ``ml-dsa-65-hash:`` keys).
"""

from __future__ import annotations

import hashlib
import re

from Crypto.Hash import keccak

from .keys import Ed25519KeyPair, KeyPair, MlDsa65KeyPair, PublicKey
from .wire import (
    AnyPublicKeyHandle,
    DeterministicAccountStateInit,
    UniversalStateInit,
    decode_universal_state_init,
    format_public_key_handle,
    to_wire_public_key_handle,
)

__all__ = [
    "decode_universal_state_init",
    "derive_deterministic_account_id",
    "derive_universal_account_id",
    "is_deterministic_account_id",
    "is_universal_account_id",
    "public_key_handle",
]

_DETERMINISTIC_ID_RE = re.compile(r"0s[0-9a-f]{40}")
_UNIVERSAL_ID_RE = re.compile(r"0u[0-9a-hjkmnp-tv-z]{51}[0g]")
_CROCKFORD_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"


def _keccak256(data: bytes) -> bytes:
    """Keccak-256 as Ethereum and NEP-616 define it: the original ``0x01`` padding.

    ``hashlib.sha3_256`` runs the same permutation with FIPS-202 padding and
    so produces different digests; pycryptodome's ``keccak`` is the original.
    """
    return keccak.new(digest_bits=256, data=data).digest()


def _crockford_b32(digest: bytes) -> str:
    """Encode a 32-byte digest into 52 lowercase Crockford base32 symbols, MSB-first."""
    if len(digest) != 32:
        raise ValueError(f"Expected 32-byte digest, got {len(digest)}")
    out: list[str] = []
    acc = 0
    nbits = 0
    for byte in digest:
        acc = (acc << 8) | byte
        nbits += 8
        while nbits >= 5:
            nbits -= 5
            out.append(_CROCKFORD_ALPHABET[(acc >> nbits) & 0x1F])
    if nbits:
        out.append(_CROCKFORD_ALPHABET[(acc << (5 - nbits)) & 0x1F])
    return "".join(out)


def derive_deterministic_account_id(state_init: DeterministicAccountStateInit) -> str:
    """The NEP-616 account ID that ``state_init`` creates (the receiver for the action)."""
    digest = _keccak256(state_init.to_borsh())
    return "0s" + digest[12:32].hex()


def is_deterministic_account_id(account_id: str) -> bool:
    """Whether ``account_id`` has the NEP-616 shape (``0s`` + 40 lowercase hex digits)."""
    return _DETERMINISTIC_ID_RE.fullmatch(account_id) is not None


def public_key_handle(key: str | PublicKey | KeyPair | AnyPublicKeyHandle) -> str:
    """Return the canonical on-trie public key handle string.

    Ed25519 and Secp256k1 keys return ``ed25519:...`` / ``secp256k1:...``;
    ML-DSA-65 keys are hashed with ``SHA3-256(b"near:ml-dsa-65-pubkey-hash:v1" + pk)``
    to ``ml-dsa-65-hash:...``.
    """
    return format_public_key_handle(to_wire_public_key_handle(key))


def derive_universal_account_id(
    target: UniversalStateInit | PublicKey | KeyPair | str | bytes,
) -> str:
    """Derive the NEP-655 ``0u`` account ID for ``target``.

    Accepts a :class:`~near.wire.UniversalStateInit`, raw serialized state-init
    ``bytes`` (hashed verbatim), or a single public key / key pair / key string
    (shorthand for a key-only ``UniversalStateInit(access_keys=[target])``).
    """
    if isinstance(target, (bytes, bytearray, memoryview)):
        raw = bytes(target)
    elif isinstance(target, UniversalStateInit):
        raw = target.to_borsh()
    elif isinstance(target, (PublicKey, Ed25519KeyPair, MlDsa65KeyPair, str)):
        raw = UniversalStateInit(access_keys=[to_wire_public_key_handle(target)]).to_borsh()
    else:
        raise TypeError(
            "target must be UniversalStateInit, bytes, PublicKey, KeyPair, or str, "
            f"got {type(target).__name__}"
        )
    digest = hashlib.sha3_256(raw).digest()
    return "0u" + _crockford_b32(digest)


def is_universal_account_id(account_id: str) -> bool:
    """Whether ``account_id`` has the canonical NEP-655 ``0u`` shape (54 chars)."""
    return _UNIVERSAL_ID_RE.fullmatch(account_id) is not None
