"""Borsh wire types for NEAR transactions (pyborsh/Pydantic models).

Variant declaration order IS the Borsh discriminant and must match nearcore
exactly — reordering anything here breaks every signature this library
produces. Reference: nearcore 2.15 ``core/primitives/src/{transaction.rs,
action/mod.rs, action/delegate.rs, universal_state_init.rs}``,
``core/primitives-core/src/{account.rs, global_contract.rs,
deterministic_account_id.rs}`` and near-kit-ts ``src/core/schema.ts``.

The single-variant versioned enum ``DeterministicAccountStateInit`` and the
``Transaction::V1`` tag are modeled with an explicit leading ``u8`` field
pinned by a ``Literal``: a one-member union gives pyborsh no discriminant to
write, and the byte is identical either way.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast

import base58
from pyborsh import U8, U16, U64, U128, Borsh, BorshDeserializationError, BorshEnum, Bytes
from pydantic import BaseModel, ValidationError, field_validator

from .errors import InvalidAccountIdError, InvalidKeyError
from .keys import (
    ED25519_PREFIX,
    ML_DSA_65_HASH_PREFIX,
    SECP256K1_PREFIX,
    KeyPair,
    KeyType,
    PublicKey,
    _b58decode,
    _ml_dsa_65_public_key_hash,
    is_valid_account_id,
)

if TYPE_CHECKING:
    from .keys import Signer

# NEP-461 domain tags: prepended (as borsh u32) before hashing so signatures
# over these payloads can never collide with transaction signatures.
NEP366_DELEGATE_PREFIX = (1 << 30) + 366  # meta-transactions
NEP413_MESSAGE_TAG = (1 << 31) + 413  # off-chain message signing

# A gas key may allocate at most this many parallel nonce lanes (nearcore
# AccessKeyPermission::MAX_NONCES_FOR_GAS_KEY).
MAX_GAS_KEY_NONCES = 1024

# Reserved method name for NEP-667 unsigned external contract calls.
EXTERNAL_CALL_METHOD = "__external_call"


class PublicKeyWire(BorshEnum):
    """PublicKey enum: 0 = Ed25519, 1 = Secp256k1, 2 = ML-DSA-65."""

    class Ed25519(Borsh, BaseModel):
        variant: Literal["Ed25519"] = "Ed25519"
        data: Annotated[bytes, Bytes(32)]

    class Secp256k1(Borsh, BaseModel):
        variant: Literal["Secp256k1"] = "Secp256k1"
        data: Annotated[bytes, Bytes(64)]

    class MlDsa65(Borsh, BaseModel):
        variant: Literal["MlDsa65"] = "MlDsa65"
        data: Annotated[bytes, Bytes(1952)]


AnyPublicKey = PublicKeyWire.Ed25519 | PublicKeyWire.Secp256k1 | PublicKeyWire.MlDsa65


class PublicKeyHandleWire(BorshEnum):
    """Compact on-trie public key handle: 0 = Ed25519 (32 B), 1 = Secp256k1 (64 B),
    3 = MlDsa65Hash (32 B). Tag 2 (full ML-DSA-65) is reserved and rejected here.
    """

    class Ed25519(Borsh, BaseModel):
        variant: Literal["Ed25519"] = "Ed25519"
        data: Annotated[bytes, Bytes(32)]

    class Secp256k1(Borsh, BaseModel):
        variant: Literal["Secp256k1"] = "Secp256k1"
        data: Annotated[bytes, Bytes(64)]

    # pyborsh 1.1.0 skips `_`-prefixed nested enum classes, so keep this
    # non-underscored and omit it from AnyPublicKeyHandle: MlDsa65Hash keeps
    # tag 3 while tag 2 raises on decode.
    class ReservedMlDsa65Full(Borsh, BaseModel):
        variant: Literal["ReservedMlDsa65Full"] = "ReservedMlDsa65Full"

    class MlDsa65Hash(Borsh, BaseModel):
        variant: Literal["MlDsa65Hash"] = "MlDsa65Hash"
        data: Annotated[bytes, Bytes(32)]


AnyPublicKeyHandle = (
    PublicKeyHandleWire.Ed25519 | PublicKeyHandleWire.Secp256k1 | PublicKeyHandleWire.MlDsa65Hash
)

_HANDLE_TAG_BY_VARIANT: dict[str, int] = {
    "Ed25519": 0,
    "Secp256k1": 1,
    "MlDsa65Hash": 3,
}
_HANDLE_PREFIX_BY_VARIANT: dict[str, str] = {
    "Ed25519": ED25519_PREFIX,
    "Secp256k1": SECP256K1_PREFIX,
    "MlDsa65Hash": ML_DSA_65_HASH_PREFIX,
}
_HANDLE_TYPES = (
    PublicKeyHandleWire.Ed25519,
    PublicKeyHandleWire.Secp256k1,
    PublicKeyHandleWire.MlDsa65Hash,
)
_HANDLE_WIRE_BY_TYPE = {
    KeyType.ED25519: PublicKeyHandleWire.Ed25519,
    KeyType.SECP256K1: PublicKeyHandleWire.Secp256k1,
}


def _handle_sort_key(handle: AnyPublicKeyHandle) -> tuple[int, bytes]:
    """Canonical ordering matching nearcore's ``PublicKeyHandle`` ``Ord``."""
    return (_HANDLE_TAG_BY_VARIANT[handle.variant], handle.data)


def to_wire_public_key_handle(
    key: str | PublicKey | KeyPair | AnyPublicKeyHandle,
) -> AnyPublicKeyHandle:
    """Convert a public key, key pair, string, or handle to a wire ``PublicKeyHandle``."""
    if isinstance(key, _HANDLE_TYPES):
        return key
    if isinstance(key, str) and key.startswith(ML_DSA_65_HASH_PREFIX):
        raw = _b58decode(key[len(ML_DSA_65_HASH_PREFIX) :], key)
        if len(raw) != 32:
            raise InvalidKeyError(f"ml-dsa-65-hash handle must be 32 bytes, got {len(raw)}")
        return PublicKeyHandleWire.MlDsa65Hash(data=raw)
    pk = PublicKey.parse(key) if isinstance(key, str) else getattr(key, "public_key", key)
    if not isinstance(pk, PublicKey):
        raise TypeError(f"Expected public key, key pair, handle, or str, got {type(key).__name__}")
    if pk.key_type == KeyType.ML_DSA_65:
        return PublicKeyHandleWire.MlDsa65Hash(data=_ml_dsa_65_public_key_hash(pk.data))
    return cast("AnyPublicKeyHandle", _HANDLE_WIRE_BY_TYPE[pk.key_type](data=pk.data))


def format_public_key_handle(handle: AnyPublicKeyHandle) -> str:
    """Format a wire ``PublicKeyHandle`` as ``ed25519:...``, ``secp256k1:...``,
    or ``ml-dsa-65-hash:...``.
    """
    return _HANDLE_PREFIX_BY_VARIANT[handle.variant] + base58.b58encode(handle.data).decode()


class SignatureWire(BorshEnum):
    """Signature enum: 0 = Ed25519 (64 B), 1 = Secp256k1 (65 B), 2 = ML-DSA-65 (3309 B)."""

    class Ed25519(Borsh, BaseModel):
        variant: Literal["Ed25519"] = "Ed25519"
        data: Annotated[bytes, Bytes(64)]

    class Secp256k1(Borsh, BaseModel):
        variant: Literal["Secp256k1"] = "Secp256k1"
        data: Annotated[bytes, Bytes(65)]

    class MlDsa65(Borsh, BaseModel):
        variant: Literal["MlDsa65"] = "MlDsa65"
        data: Annotated[bytes, Bytes(3309)]


AnySignature = SignatureWire.Ed25519 | SignatureWire.Secp256k1 | SignatureWire.MlDsa65


# ---------------------------------------------------------------------------
# Access keys (including gas keys)
# ---------------------------------------------------------------------------


class GasKeyInfo(Borsh, BaseModel):
    """A gas key's prepaid gas balance and its number of parallel nonce lanes."""

    balance: Annotated[int, U128]
    num_nonces: Annotated[int, U16]


class FunctionCallPermission(Borsh, BaseModel):
    """The restriction shared by ``FunctionCall`` and ``GasKeyFunctionCall`` keys."""

    # NOTE: the width annotation must live INSIDE the union arm
    # (Annotated[int, U128] | None) to encode Option<u128>.
    allowance: Annotated[int, U128] | None
    receiver_id: str
    method_names: list[str]


class AccessKeyPermission(BorshEnum):
    """AccessKeyPermission enum: 0 = FunctionCall, 1 = FullAccess,
    2 = GasKeyFunctionCall, 3 = GasKeyFullAccess.

    nearcore's ``GasKeyFunctionCall(GasKeyInfo, FunctionCallPermission)`` is a
    tuple variant; a struct with those two fields in that order is
    byte-identical.
    """

    class FunctionCall(FunctionCallPermission):
        variant: Literal["FunctionCall"] = "FunctionCall"

    class FullAccess(Borsh, BaseModel):
        variant: Literal["FullAccess"] = "FullAccess"

    class GasKeyFunctionCall(Borsh, BaseModel):
        variant: Literal["GasKeyFunctionCall"] = "GasKeyFunctionCall"
        gas_key_info: GasKeyInfo
        function_call: FunctionCallPermission

    class GasKeyFullAccess(Borsh, BaseModel):
        variant: Literal["GasKeyFullAccess"] = "GasKeyFullAccess"
        gas_key_info: GasKeyInfo


AnyAccessKeyPermission = (
    AccessKeyPermission.FunctionCall
    | AccessKeyPermission.FullAccess
    | AccessKeyPermission.GasKeyFunctionCall
    | AccessKeyPermission.GasKeyFullAccess
)


class AccessKey(Borsh, BaseModel):
    nonce: Annotated[int, U64]
    permission: AnyAccessKeyPermission


# ---------------------------------------------------------------------------
# Global contracts and NEP-616 deterministic accounts
# ---------------------------------------------------------------------------


class GlobalContractDeployMode(BorshEnum):
    """How a published contract is referenced: 0 = CodeHash (immutable),
    1 = AccountId (the publisher can re-publish and every user follows)."""

    class CodeHash(Borsh, BaseModel):
        variant: Literal["CodeHash"] = "CodeHash"

    class AccountId(Borsh, BaseModel):
        variant: Literal["AccountId"] = "AccountId"


AnyGlobalContractDeployMode = GlobalContractDeployMode.CodeHash | GlobalContractDeployMode.AccountId


class GlobalContractIdentifier(BorshEnum):
    """GlobalContractIdentifier enum: 0 = CodeHash([u8; 32]), 1 = AccountId(String).

    nearcore's tuple variants carry the value directly; a single-field struct
    serializes identically.
    """

    class CodeHash(Borsh, BaseModel):
        variant: Literal["CodeHash"] = "CodeHash"
        code_hash: Annotated[bytes, Bytes(32)]

    class AccountId(Borsh, BaseModel):
        variant: Literal["AccountId"] = "AccountId"
        account_id: str


AnyGlobalContractIdentifier = GlobalContractIdentifier.CodeHash | GlobalContractIdentifier.AccountId


def _as_state_init_bytes(value: Any, label: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(f"state-init {label} must be bytes-like, got {type(value).__name__}")
    return bytes(value)


def _canonical_state_init_data(value: Any) -> list[tuple[bytes, bytes]]:
    entries: Iterable[tuple[Any, Any]] = value.items() if isinstance(value, Mapping) else value
    ordered = sorted(
        ((_as_state_init_bytes(k, "key"), _as_state_init_bytes(v, "value")) for k, v in entries),
        key=lambda kv: kv[0],
    )
    for (left, _), (right, _) in pairwise(ordered):
        if left == right:
            raise ValueError(f"duplicate state-init key: {left!r}")
    return ordered


class DeterministicAccountStateInit(Borsh, BaseModel):
    """NEP-616 state init: nearcore's single-variant versioned enum (V1 = tag 0).

    ``data`` is a ``BTreeMap<Vec<u8>, Vec<u8>>`` on the wire: entries sorted
    bytewise by key, no duplicates. pyborsh writes dicts unsorted, so the map
    is held as a canonically sorted list of pairs — ``Vec<(K, V)>`` encodes to
    exactly the same bytes as a borsh map. Mappings are accepted on input.
    """

    # Tag-field trick: pyborsh resolves an Annotated field's Borsh marker before
    # it infers anything from the base type, so the U8 wins and this is written
    # and read as one raw byte — a bare Literal field would never be serialized
    # at all. Verified on pyborsh 1.0.1 and 1.1.0; the near-kit-ts V1 golden
    # vector in tests/unit/test_wire_parity.py guards it.
    version: Annotated[Literal[0], U8] = 0
    code: AnyGlobalContractIdentifier
    data: list[tuple[bytes, bytes]] = []

    @field_validator("data", mode="before")
    @classmethod
    def _canonical_entries(cls, value: Any) -> list[tuple[bytes, bytes]]:
        return _canonical_state_init_data(value)

    @classmethod
    def from_borsh(cls, data: bytes) -> Self:
        obj = super().from_borsh(data)
        if obj.to_borsh() != data:
            raise ValueError(
                "Non-canonical DeterministicAccountStateInit: data keys must be strictly ascending"
            )
        return obj


class _OptionalCode(BorshEnum):
    """``Option<GlobalContractIdentifier>`` (pyborsh cannot nest ``| None`` over a BorshEnum)."""

    class Absent(Borsh, BaseModel):
        variant: Literal["Absent"] = "Absent"

    class Present(Borsh, BaseModel):
        variant: Literal["Present"] = "Present"
        code: AnyGlobalContractIdentifier


class _UsiWire(Borsh, BaseModel):
    version: Annotated[Literal[0], U8] = 0
    code: _OptionalCode.Absent | _OptionalCode.Present = _OptionalCode.Absent()
    data: list[tuple[bytes, bytes]] = []
    access_keys: list[AnyPublicKeyHandle] = []


class UniversalStateInit(Borsh, BaseModel):
    """NEP-655 universal account initial state: versioned enum (V1 = tag 0).

    ``code`` is an optional global contract identifier (``None`` for key-only
    accounts), ``data`` is a canonically sorted key/value map, and
    ``access_keys`` is a canonically sorted, deduplicated set of
    :class:`PublicKeyHandleWire` handles.
    """

    version: Annotated[Literal[0], U8] = 0
    code: AnyGlobalContractIdentifier | None = None
    data: list[tuple[bytes, bytes]] = []
    access_keys: list[AnyPublicKeyHandle] = []

    @field_validator("code")
    @classmethod
    def _validate_code(
        cls, value: AnyGlobalContractIdentifier | None
    ) -> AnyGlobalContractIdentifier | None:
        if isinstance(value, GlobalContractIdentifier.AccountId) and not is_valid_account_id(
            value.account_id
        ):
            raise ValueError(f"invalid global contract account_id: {value.account_id!r}")
        return value

    @field_validator("data", mode="before")
    @classmethod
    def _canonical_entries(cls, value: Any) -> list[tuple[bytes, bytes]]:
        return _canonical_state_init_data(value)

    @field_validator("access_keys", mode="before")
    @classmethod
    def _canonical_access_keys(cls, value: Any) -> list[AnyPublicKeyHandle]:
        if isinstance(value, (str, bytes, bytearray, memoryview)):
            raise TypeError("access_keys must be an iterable of keys or handles, not str or bytes")
        handles = [to_wire_public_key_handle(item) for item in value]
        handles.sort(key=_handle_sort_key)
        unique: list[AnyPublicKeyHandle] = []
        for handle in handles:
            if not unique or _handle_sort_key(handle) != _handle_sort_key(unique[-1]):
                unique.append(handle)
        return unique

    def to_borsh(self) -> bytes:
        """Canonical NEP-655 V1 Borsh encoding."""
        code: _OptionalCode.Absent | _OptionalCode.Present = (
            _OptionalCode.Absent() if self.code is None else _OptionalCode.Present(code=self.code)
        )
        return _UsiWire(code=code, data=self.data, access_keys=self.access_keys).to_borsh()

    @classmethod
    def from_borsh(cls, data: bytes) -> Self:
        """Decode raw NEP-655 V1 Borsh bytes, enforcing nearcore v88+ canonicality."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
        raw = bytes(data)
        try:
            wire = _UsiWire.from_borsh(raw)
            code = wire.code.code if isinstance(wire.code, _OptionalCode.Present) else None
            usi = cls(code=code, data=list(dict(wire.data).items()), access_keys=wire.access_keys)
        except (BorshDeserializationError, ValidationError, UnicodeDecodeError) as exc:
            raise ValueError(f"Malformed UniversalStateInit: {exc}") from exc
        if usi.to_borsh() != raw:
            raise ValueError(
                "Non-canonical UniversalStateInit: entries and keys must be strictly ascending"
            )
        return usi


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


class TransactionNonce(BorshEnum):
    """TransactionNonce enum: 0 = Nonce {nonce}, 1 = GasKeyNonce {nonce, nonce_index}."""

    class Nonce(Borsh, BaseModel):
        variant: Literal["Nonce"] = "Nonce"
        nonce: Annotated[int, U64]

    class GasKeyNonce(Borsh, BaseModel):
        variant: Literal["GasKeyNonce"] = "GasKeyNonce"
        nonce: Annotated[int, U64]
        nonce_index: Annotated[int, U16]


AnyTransactionNonce = TransactionNonce.Nonce | TransactionNonce.GasKeyNonce


class NonceMode(BorshEnum):
    """NonceMode enum: 0 = Monotonic (nonce > current), 1 = Strict (nonce == current + 1)."""

    class Monotonic(Borsh, BaseModel):
        variant: Literal["Monotonic"] = "Monotonic"

    class Strict(Borsh, BaseModel):
        variant: Literal["Strict"] = "Strict"


AnyNonceMode = NonceMode.Monotonic | NonceMode.Strict


class Action(BorshEnum):
    """The NEAR Action enum. Declaration order = protocol discriminants 0..15."""

    class CreateAccount(Borsh, BaseModel):
        variant: Literal["CreateAccount"] = "CreateAccount"

    class DeployContract(Borsh, BaseModel):
        variant: Literal["DeployContract"] = "DeployContract"
        code: bytes

    class FunctionCall(Borsh, BaseModel):
        variant: Literal["FunctionCall"] = "FunctionCall"
        method_name: str
        args: bytes
        gas: Annotated[int, U64]
        deposit: Annotated[int, U128]

    class Transfer(Borsh, BaseModel):
        variant: Literal["Transfer"] = "Transfer"
        deposit: Annotated[int, U128]

    class Stake(Borsh, BaseModel):
        variant: Literal["Stake"] = "Stake"
        stake: Annotated[int, U128]
        public_key: AnyPublicKey

    class AddKey(Borsh, BaseModel):
        variant: Literal["AddKey"] = "AddKey"
        public_key: AnyPublicKey
        access_key: AccessKey

    class DeleteKey(Borsh, BaseModel):
        variant: Literal["DeleteKey"] = "DeleteKey"
        public_key: AnyPublicKey

    class DeleteAccount(Borsh, BaseModel):
        variant: Literal["DeleteAccount"] = "DeleteAccount"
        beneficiary_id: str

    class SignedDelegate(Borsh, BaseModel):
        variant: Literal["SignedDelegate"] = "SignedDelegate"
        delegate_action: DelegateAction
        signature: AnySignature

    class DeployGlobalContract(Borsh, BaseModel):
        variant: Literal["DeployGlobalContract"] = "DeployGlobalContract"
        code: bytes
        deploy_mode: AnyGlobalContractDeployMode

    class UseGlobalContract(Borsh, BaseModel):
        variant: Literal["UseGlobalContract"] = "UseGlobalContract"
        contract_identifier: AnyGlobalContractIdentifier

    class DeterministicStateInit(Borsh, BaseModel):
        variant: Literal["DeterministicStateInit"] = "DeterministicStateInit"
        state_init: DeterministicAccountStateInit
        deposit: Annotated[int, U128]

    class TransferToGasKey(Borsh, BaseModel):
        variant: Literal["TransferToGasKey"] = "TransferToGasKey"
        public_key: AnyPublicKey
        deposit: Annotated[int, U128]

    class WithdrawFromGasKey(Borsh, BaseModel):
        variant: Literal["WithdrawFromGasKey"] = "WithdrawFromGasKey"
        public_key: AnyPublicKey
        amount: Annotated[int, U128]

    # Slot 14 (DelegateV2) was removed in nearcore protocol v87; kept as a
    # placeholder (see PublicKeyHandleWire) and omitted from AnyAction/NonDelegateAction.
    class DelegateV2Placeholder(Borsh, BaseModel):
        variant: Literal["DelegateV2Placeholder"] = "DelegateV2Placeholder"

    class UniversalStateInit(Borsh, BaseModel):
        variant: Literal["UniversalStateInit"] = "UniversalStateInit"
        state_init: bytes
        deposit: Annotated[int, U128]


AnyAction = (
    Action.CreateAccount
    | Action.DeployContract
    | Action.FunctionCall
    | Action.Transfer
    | Action.Stake
    | Action.AddKey
    | Action.DeleteKey
    | Action.DeleteAccount
    | Action.SignedDelegate
    | Action.DeployGlobalContract
    | Action.UseGlobalContract
    | Action.DeterministicStateInit
    | Action.TransferToGasKey
    | Action.WithdrawFromGasKey
    | Action.UniversalStateInit
)

# Actions permitted inside a delegate action (nearcore's NonDelegateAction):
# excludes SignedDelegate (8), removed DelegateV2 (14), and WithdrawFromGasKey
# (13, rejected in delegates since protocol v87). A subset union keeps the
# parent's discriminants.
NonDelegateAction = (
    Action.CreateAccount
    | Action.DeployContract
    | Action.FunctionCall
    | Action.Transfer
    | Action.Stake
    | Action.AddKey
    | Action.DeleteKey
    | Action.DeleteAccount
    | Action.DeployGlobalContract
    | Action.UseGlobalContract
    | Action.DeterministicStateInit
    | Action.TransferToGasKey
    | Action.UniversalStateInit
)


class DelegateAction(Borsh, BaseModel):
    """NEP-366 delegate action: intent signed by a user, relayed by someone else."""

    sender_id: str
    receiver_id: str
    actions: list[NonDelegateAction]
    nonce: Annotated[int, U64]
    max_block_height: Annotated[int, U64]
    public_key: AnyPublicKey


Action.SignedDelegate.model_rebuild()


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------


class Transaction(Borsh, BaseModel):
    """A V0 NEAR transaction (the standard, tag-less wire format)."""

    signer_id: str
    public_key: AnyPublicKey
    nonce: Annotated[int, U64]
    receiver_id: str
    block_hash: Annotated[bytes, Bytes(32)]
    actions: list[AnyAction]


class SignedTransaction(Borsh, BaseModel):
    transaction: Transaction
    signature: AnySignature


class TransactionV1(Borsh, BaseModel):
    """A V1 transaction: gas-key nonces and strict nonce mode (nearcore 2.13).

    On the wire a V1 transaction is ``[0x01] ++ borsh(TransactionV1)`` while V0
    stays tag-less; the leading ``version`` field writes that tag so
    ``to_borsh()`` is the exact signing payload.
    """

    version: Annotated[Literal[1], U8] = 1  # tag-field trick: see DeterministicAccountStateInit
    signer_id: str
    public_key: AnyPublicKey
    nonce: AnyTransactionNonce
    receiver_id: str
    block_hash: Annotated[bytes, Bytes(32)]
    actions: list[AnyAction]
    nonce_mode: AnyNonceMode = NonceMode.Monotonic()


class SignedTransactionV1(Borsh, BaseModel):
    """``[0x01] ++ borsh(TransactionV1) ++ borsh(Signature)`` — plain concatenation."""

    transaction: TransactionV1
    signature: AnySignature


AnyTransaction = Transaction | TransactionV1


class Nep413Payload(Borsh, BaseModel):
    """NEP-413 message payload (hashed together with the NEP413_MESSAGE_TAG)."""

    message: str
    nonce: Annotated[bytes, Bytes(32)]
    recipient: str
    callback_url: str | None


class _EccWire(Borsh, BaseModel):
    escape: Annotated[Literal[0xFF], U8] = 0xFF
    version: Annotated[Literal[0], U8] = 0
    contract_id: str
    payload: bytes
    state_init: bytes | None = None


@dataclass(frozen=True, init=False)
class ExternalCall:
    """NEP-667 unsigned external contract call (``__external_call``).

    Wire layout: ``0xFF 0x00 || borsh(contract_id) || borsh(payload) ||
    Option<RawStateInit>``.
    """

    contract_id: str
    payload: bytes
    state_init: bytes | None

    def __init__(
        self,
        contract_id: str,
        payload: bytes,
        state_init: UniversalStateInit | bytes | None = None,
    ) -> None:
        if not isinstance(contract_id, str):
            raise TypeError(f"contract_id must be str, got {type(contract_id).__name__}")
        if not is_valid_account_id(contract_id):
            raise InvalidAccountIdError(contract_id)
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")
        if state_init is None:
            raw_state_init: bytes | None = None
        elif isinstance(state_init, UniversalStateInit):
            raw_state_init = state_init.to_borsh()
        elif isinstance(state_init, (bytes, bytearray, memoryview)):
            raw_state_init = bytes(state_init)
        else:
            raise TypeError(
                "state_init must be UniversalStateInit, bytes, or None, "
                f"got {type(state_init).__name__}"
            )
        object.__setattr__(self, "contract_id", contract_id)
        object.__setattr__(self, "payload", bytes(payload))
        object.__setattr__(self, "state_init", raw_state_init)

    def to_bytes(self) -> bytes:
        return _EccWire(
            contract_id=self.contract_id, payload=self.payload, state_init=self.state_init
        ).to_borsh()

    def to_base64(self) -> str:
        return base64.b64encode(self.to_bytes()).decode()

    @classmethod
    def from_bytes(cls, data: bytes) -> ExternalCall:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
        try:
            wire = _EccWire.from_borsh(bytes(data))
        except (BorshDeserializationError, ValidationError, UnicodeDecodeError) as exc:
            raise ValueError(f"Malformed ExternalCall: {exc}") from exc
        return cls(wire.contract_id, wire.payload, state_init=wire.state_init)

    @classmethod
    def from_base64(cls, text: str) -> ExternalCall:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if not text:
            raise ValueError("Malformed ExternalCall: empty base64 string")
        try:
            raw = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Malformed ExternalCall: invalid base64") from exc
        return cls.from_bytes(raw)

    def _call_hash_bytes(self) -> bytes:
        return hashlib.sha256(
            _EccWire(contract_id=self.contract_id, payload=self.payload, state_init=None).to_borsh()
        ).digest()

    def call_hash(self) -> str:
        """Base58 SHA-256 of the external call excluding ``state_init``."""
        return base58.b58encode(self._call_hash_bytes()).decode()

    def unique_id(self, block_height: int) -> str:
        """Base58 unique ID at ``block_height``: ``SHA-256(call_hash || u64_le(block_height))``."""
        if isinstance(block_height, bool) or not isinstance(block_height, int):
            raise TypeError(f"block_height must be an int, got {type(block_height).__name__}")
        if not 0 <= block_height < (1 << 64):
            raise ValueError(f"block_height must be in 0..=2^64-1, got {block_height}")
        digest = hashlib.sha256(
            self._call_hash_bytes() + block_height.to_bytes(8, "little")
        ).digest()
        return base58.b58encode(digest).decode()


# ---------------------------------------------------------------------------
# Conversions and signing
# ---------------------------------------------------------------------------

_PK_WIRE_BY_TYPE = {
    KeyType.ED25519: PublicKeyWire.Ed25519,
    KeyType.SECP256K1: PublicKeyWire.Secp256k1,
    KeyType.ML_DSA_65: PublicKeyWire.MlDsa65,
}
_SIG_WIRE_BY_TYPE = {
    KeyType.ED25519: SignatureWire.Ed25519,
    KeyType.SECP256K1: SignatureWire.Secp256k1,
    KeyType.ML_DSA_65: SignatureWire.MlDsa65,
}


def to_wire_public_key(public_key: PublicKey) -> AnyPublicKey:
    wire_cls = _PK_WIRE_BY_TYPE.get(public_key.key_type)
    if wire_cls is None:
        raise InvalidKeyError(f"Unsupported key type: {public_key.key_type}")
    return cast("AnyPublicKey", wire_cls(data=public_key.data))


def to_wire_signature(key_type: KeyType, data: bytes) -> AnySignature:
    wire_cls = _SIG_WIRE_BY_TYPE.get(key_type)
    if wire_cls is None:
        raise InvalidKeyError(f"Unsupported key type: {key_type}")
    return cast("AnySignature", wire_cls(data=data))


def to_global_contract_identifier(
    *, code_hash: str | bytes | None = None, account_id: str | None = None
) -> AnyGlobalContractIdentifier:
    """A global contract reference from exactly one of a code hash or a publisher account.

    ``code_hash`` is a base58 string (as the RPC reports it) or 32 raw bytes.
    """
    if (code_hash is None) == (account_id is None):
        raise ValueError("Pass exactly one of code_hash= or account_id=")
    if account_id is not None:
        return GlobalContractIdentifier.AccountId(account_id=account_id)
    if isinstance(code_hash, str):
        try:
            raw = base58.b58decode(code_hash)
        except ValueError as exc:
            raise ValueError(f"code_hash is not valid base58: {code_hash!r}") from exc
    else:
        raw = bytes(cast("bytes", code_hash))
    if len(raw) != 32:
        raise ValueError(f"code_hash must be 32 bytes, got {len(raw)}")
    return GlobalContractIdentifier.CodeHash(code_hash=raw)


def sign_transaction(tx: AnyTransaction, signer: Signer) -> tuple[str, bytes]:
    """Sign a transaction; returns (base58 tx hash, wire bytes of the signed transaction).

    The hash is SHA-256 of the transaction's wire bytes — for V1 that
    includes the version tag, exactly as nearcore hashes it.
    """
    raw = tx.to_borsh()
    tx_hash = hashlib.sha256(raw).digest()
    signature = to_wire_signature(signer.public_key.key_type, signer.sign(tx_hash))
    signed: SignedTransaction | SignedTransactionV1 = (
        SignedTransactionV1(transaction=tx, signature=signature)
        if isinstance(tx, TransactionV1)
        else SignedTransaction(transaction=tx, signature=signature)
    )
    return base58.b58encode(tx_hash).decode(), signed.to_borsh()


def delegate_action_signing_hash(delegate: DelegateAction) -> bytes:
    """The SHA-256 hash a NEP-366 delegate-action signature is made over.

    Per NEP-461, the payload is the u32 domain prefix (2^30 + 366, borsh
    little-endian) followed by the borsh of the DelegateAction.
    """
    prefix = NEP366_DELEGATE_PREFIX.to_bytes(4, "little")
    return hashlib.sha256(prefix + delegate.to_borsh()).digest()
