"""The synchronous NEAR client."""

from __future__ import annotations

import base64 as b64
import copy
import threading
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any, Self, cast

from . import _core
from .delegate import decode_signed_delegate, sign_delegate_action
from .errors import (
    AccessKeyNotFoundError,
    AccountNotFoundError,
    ContractNotFoundError,
    InvalidNonceError,
    RpcError,
    TransactionExpiredError,
    UninitializedAccountError,
)
from .keys import PublicKey, Signer
from .models import AccessKeyView, AccountView, ContractCode, KeyInfo, TransactionResult
from .nep413 import SignedMessage, sign_message as _nep413_sign
from .rpc import RpcTransport, raise_for_execution_failure
from .tokens import (
    FTMetadata,
    TokenAmount,
    as_token_amount,
    ft_transfer_action,
    ft_transfer_call_action,
    nft_transfer_action,
    storage_deposit_action,
)
from .units import DEFAULT_GAS, ZERO, Amount, Gas
from .wire import (
    Action,
    AnyAction,
    DelegateAction,
    DeterministicAccountStateInit,
    ExternalCall,
    NonDelegateAction,
    UniversalStateInit,
    sign_transaction,
    to_wire_public_key,
)

__all__ = ["Near"]


class Near:
    """A NEAR client holding one signer, a nonce cache, and a connection pool.

    Zero-argument construction discovers config from ``NEAR_NETWORK``,
    ``NEAR_RPC_URL``, ``NEAR_ACCOUNT_ID``, ``NEAR_PRIVATE_KEY``, falling back
    to ``~/.near-credentials`` when only an account is known::

        near = Near()  # env discovery
        near = Near(network="testnet", account_id="alice.testnet", private_key="ed25519:...")
        near = Near.from_file("alice.testnet", network="testnet")
    """

    def __init__(
        self,
        network: str | None = None,
        *,
        rpc_url: str | None = None,
        account_id: str | None = None,
        private_key: str | None = None,
        signer: Signer | None = None,
        timeout: float = 30.0,
        retries: int = 4,
        credentials_dir: Any = None,
    ) -> None:
        self.network = _core.resolve_network(network)
        self.rpc_url = _core.resolve_rpc_url(self.network, rpc_url)
        self.signer = _core.resolve_signer(
            network=self.network,
            account_id=account_id,
            private_key=private_key,
            signer=signer,
            credentials_dir=credentials_dir,
        )
        self._transport = RpcTransport(self.rpc_url, timeout=timeout, retries=retries)
        self._owns_transport = True
        self._nonces = _core.NonceCache()
        self._strict_locks: dict[str, threading.Lock] = {}
        self._ft_meta: dict[str, FTMetadata] = {}
        self._nft_meta: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_file(
        cls,
        account_id: str,
        network: str = "mainnet",
        *,
        credentials_dir: Any = None,
        **kwargs: Any,
    ) -> Near:
        """A client signing as ``account_id`` using ``~/.near-credentials``."""
        from .keys import load_credentials

        signer = load_credentials(account_id, network, credentials_dir=credentials_dir)
        return cls(network, signer=signer, **kwargs)

    def with_signer(self, signer: Signer) -> Near:
        """A copy of this client using a different signer (shares the connection pool)."""
        clone = object.__new__(Near)
        clone.__dict__.update(self.__dict__)
        clone.signer = signer
        clone._owns_transport = False
        clone._nonces = _core.NonceCache()
        clone._strict_locks = {}
        return clone

    # ------------------------------------------------------------------
    # Reads (no signer required)
    # ------------------------------------------------------------------

    def view(
        self,
        contract_id: str,
        method: str,
        args: dict[str, Any] | Sequence[Any] | bytes | None = None,
        *,
        block: int | str | None = None,
        state_init: DeterministicAccountStateInit | UniversalStateInit | bytes | None = None,
    ) -> Any:
        """Call a read-only contract method. Free; returns the JSON-decoded result."""
        from .actions import encode_args

        args_b64 = b64.b64encode(encode_args(args)).decode()
        result = self._transport.call(
            "query", _core.view_params(contract_id, method, args_b64, block, state_init)
        )
        return _core.decode_view_result(result, contract_id, method)

    def balance(self, account_id: str | None = None) -> Amount:
        """The account's liquid balance (defaults to the signer's account)."""
        return self.account(account_id).amount

    def account(self, account_id: str | None = None) -> AccountView:
        """Account state: balance, locked stake, storage, code hash."""
        target = _core.default_account_id(self.signer, account_id)
        result = self._transport.call("query", _core.account_params(target))
        return AccountView.model_validate(result)

    def account_exists(self, account_id: str) -> bool:
        try:
            self.account(account_id)
        except AccountNotFoundError:
            return False
        return True

    def access_keys(self, account_id: str | None = None) -> list[KeyInfo]:
        """All access keys on the account."""
        target = _core.default_account_id(self.signer, account_id)
        result = self._transport.call("query", _core.access_key_list_params(target))
        return [KeyInfo.model_validate(entry) for entry in result.get("keys", [])]

    def access_key(
        self, account_id: str, public_key: str | PublicKey, *, block: int | str | None = None
    ) -> AccessKeyView:
        """One access key's nonce and permission."""
        result = self._fetch_access_key(account_id, str(public_key), block)
        return AccessKeyView.model_validate(result)

    def gas_key_nonces(
        self, account_id: str, public_key: str | PublicKey, *, block: int | str | None = None
    ) -> list[int]:
        """The current nonce of each lane of a gas key (index = ``gas_key_index``).

        ``block`` is a height, hash or finality as in :meth:`view`; the
        default is the optimistic head, like every other read.
        """
        return self._fetch_gas_key_nonces(account_id, str(public_key), block)

    def contract_code(
        self, account_id: str | None = None, *, block: int | str | None = None
    ) -> ContractCode:
        """The WASM deployed on the account (defaults to the signer's account)."""
        target = _core.default_account_id(self.signer, account_id)
        result = self._transport.call("query", _core.contract_code_params(target, block))
        return ContractCode.model_validate(result)

    def global_contract(
        self,
        *,
        code_hash: str | bytes | None = None,
        account_id: str | None = None,
        block: int | str | None = None,
    ) -> ContractCode:
        """A published global contract's WASM, by code hash or by publisher account.

        Reads the optimistic head by default (``block`` as in :meth:`view`),
        so a fresh publish is visible without waiting for finality.
        """
        params = _core.global_contract_params(
            code_hash=code_hash, account_id=account_id, block=block
        )
        return ContractCode.model_validate(self._transport.call("query", params))

    def global_contract_exists(
        self,
        *,
        code_hash: str | bytes | None = None,
        account_id: str | None = None,
        block: int | str | None = None,
    ) -> bool:
        try:
            self.global_contract(code_hash=code_hash, account_id=account_id, block=block)
        except ContractNotFoundError:
            return False
        return True

    def transaction_status(
        self,
        tx_hash: str,
        *,
        sender_id: str | None = None,
        wait_until: str = _core.DEFAULT_WAIT,
    ) -> TransactionResult:
        """Look up a transaction by hash."""
        params = {
            "tx_hash": tx_hash,
            "sender_account_id": _core.default_account_id(self.signer, sender_id),
            "wait_until": wait_until,
        }
        return TransactionResult.model_validate(self._transport.call("tx", params))

    def rpc(self, method: str, params: Any) -> Any:
        """Escape hatch: raw JSON-RPC call (still gets typed error classification)."""
        return self._transport.call(method, params)

    # ------------------------------------------------------------------
    # Writes (require a signer)
    # ------------------------------------------------------------------

    def call(
        self,
        contract_id: str,
        method: str,
        args: dict[str, Any] | Sequence[Any] | bytes | None = None,
        *,
        gas: str | Gas = DEFAULT_GAS,
        deposit: str | Amount = ZERO,
        wait_until: str = _core.DEFAULT_WAIT,
        signer: Signer | None = None,
    ) -> TransactionResult:
        """Call a state-changing contract method (costs gas)."""
        from .actions import function_call

        action = function_call(method, args, gas=gas, deposit=deposit)
        return self.send_transaction(contract_id, [action], wait_until=wait_until, signer=signer)

    def send(
        self,
        receiver_id: str,
        amount: str | Amount,
        *,
        wait_until: str = _core.DEFAULT_WAIT,
        signer: Signer | None = None,
    ) -> TransactionResult:
        """Send NEAR tokens."""
        from .actions import transfer

        return self.send_transaction(
            receiver_id, [transfer(amount)], wait_until=wait_until, signer=signer
        )

    def send_transaction(
        self,
        receiver_id: str,
        actions: Sequence[AnyAction],
        *,
        wait_until: str = _core.DEFAULT_WAIT,
        signer: Signer | None = None,
        gas_key_index: int | None = None,
        strict_nonce: bool = False,
        nonce: int | None = None,
    ) -> TransactionResult:
        """Sign and send a (possibly multi-action) transaction atomically.

        ``gas_key_index`` signs with the signer's gas key on that nonce lane
        (gas is then paid from the key's balance); ``strict_nonce`` demands
        the nonce be exactly the current one plus one instead of merely
        larger — concurrent strict sends on one key (or lane) therefore run
        one at a time, where monotonic sends overlap freely. Either selects
        the V1 wire format — the default stays the classic V0 bytes. Pass
        ``nonce`` to supply an exact nonce directly, bypassing the client's
        nonce cache and nonce-collision retries.
        """
        active = _core.require_signer(signer or self.signer)
        lane = _core.validate_gas_key_index(gas_key_index)
        explicit_nonce = _core.validate_nonce(nonce)
        action_list = list(actions)
        can_bootstrap = (
            explicit_nonce is None
            and lane is None
            and _core.is_universal_bootstrap(active, receiver_id, action_list)
        )
        key = _core.NonceCache.key(active, lane)
        last_error: Exception | None = None
        strict_base: int | None = None  # the node-reported nonce after a strict-mode miss

        # Overlapping strict sends on one key (or gas-key lane) would each fetch the
        # same nonce and collide, so they take turns: the key's lock is held from the
        # fetch through the send and any nonce retry. Monotonic sends stay lock-free
        # (the cache reserves a distinct nonce for each).
        guard = self._strict_lock(key) if strict_nonce and explicit_nonce is None else nullcontext()
        with guard:
            for attempt in range(3):
                if explicit_nonce is not None:
                    tx_nonce, used_bootstrap = explicit_nonce, False
                else:
                    tx_nonce, used_bootstrap = self._resolve_tx_nonce(
                        active,
                        lane,
                        key,
                        attempt,
                        strict_nonce=strict_nonce,
                        strict_base=strict_base,
                        can_bootstrap=can_bootstrap,
                    )
                block = self._transport.call("block", {"finality": "final"})
                block_hash = _core.block_hash_of(block)
                tx = _core.build_transaction(
                    active,
                    receiver_id,
                    action_list,
                    tx_nonce,
                    block_hash,
                    gas_key_index=lane,
                    strict_nonce=strict_nonce,
                )
                _, signed_raw = sign_transaction(tx, active)
                try:
                    result = self._transport.call(
                        "send_tx",
                        {
                            "signed_tx_base64": b64.b64encode(signed_raw).decode(),
                            "wait_until": wait_until,
                        },
                    )
                except InvalidNonceError as exc:
                    if explicit_nonce is not None:
                        raise
                    last_error = exc
                    if used_bootstrap:
                        # Do not poison the cache: retry re-reads bootstrap_nonce or
                        # switches to the access key if initialized meanwhile.
                        strict_base = None
                    else:
                        if exc.ak_nonce is not None:
                            self._nonces.sync_to(key, exc.ak_nonce)
                        # Strict mode resumes from the node-reported nonce, or re-fetches
                        # when the node gave none — resending the same nonce cannot help.
                        strict_base = exc.ak_nonce
                    continue
                except TransactionExpiredError as exc:
                    last_error = exc
                    continue
                if explicit_nonce is None:
                    self._nonces.sync_to(key, tx_nonce)
                if wait_until != "NONE":
                    raise_for_execution_failure(result)
                return TransactionResult.model_validate(result)

        raise last_error  # type: ignore[misc]

    def send_external_call(
        self,
        call: ExternalCall | bytes | str,
        *,
        wait_until: str = _core.DEFAULT_WAIT,
    ) -> TransactionResult:
        """Submit an unsigned NEP-667 external contract call (no signer required)."""
        result = self._transport.call(
            "send_tx",
            {
                "external_call_base64": _core.encode_external_call_base64(call),
                "wait_until": wait_until,
            },
        )
        if wait_until != "NONE":
            raise_for_execution_failure(result)
        return TransactionResult.model_validate(result)

    # ------------------------------------------------------------------
    # Tokens (NEP-141 fungible, NEP-171 non-fungible)
    # ------------------------------------------------------------------

    def ft_metadata(self, token_id: str) -> FTMetadata:
        """The token's NEP-148 metadata, cached for the life of this client.

        A client outliving an on-chain metadata change keeps serving the
        cached value; construct a fresh client to re-read it.
        """
        if token_id not in self._ft_meta:
            self._ft_meta[token_id] = FTMetadata.model_validate(self.view(token_id, "ft_metadata"))
        return self._ft_meta[token_id]

    def ft_balance(self, token_id: str, account_id: str | None = None) -> TokenAmount:
        """The account's token balance (defaults to the signer's account)."""
        metadata = self.ft_metadata(token_id)
        target = _core.default_account_id(self.signer, account_id)
        raw = self.view(token_id, "ft_balance_of", {"account_id": target})
        return TokenAmount(int(raw), symbol=metadata.symbol, decimals=metadata.decimals)

    def _registration_actions(
        self, token_id: str, receiver_id: str, register: bool
    ) -> list[AnyAction]:
        """A ``storage_deposit`` for the receiver — empty if registered or not asked."""
        if (
            not register
            or self.view(token_id, "storage_balance_of", {"account_id": receiver_id}) is not None
        ):
            return []
        bounds = self.view(token_id, "storage_balance_bounds")
        return [storage_deposit_action(receiver_id, Amount.yocto(int(bounds["min"])))]

    def ft_transfer(
        self,
        token_id: str,
        receiver_id: str,
        amount: str | TokenAmount,
        *,
        memo: str | None = None,
        register: bool = False,
        wait_until: str = _core.DEFAULT_WAIT,
    ) -> TransactionResult:
        """Send fungible tokens (attaches the 1 yoctoNEAR NEP-141 requires).

        ``amount`` is human units, parsed against the token's metadata:
        ``"5.25"`` or ``"5.25 USDT"``. With ``register=True``, an unregistered
        receiver gets a ``storage_deposit`` batched into the same atomic
        transaction (skipped when already registered).
        """
        value = as_token_amount(amount, self.ft_metadata(token_id))
        actions = self._registration_actions(token_id, receiver_id, register)
        actions.append(ft_transfer_action(receiver_id, value, memo))
        return self.send_transaction(token_id, actions, wait_until=wait_until)

    def ft_transfer_call(
        self,
        token_id: str,
        receiver_id: str,
        amount: str | TokenAmount,
        msg: str,
        *,
        memo: str | None = None,
        register: bool = False,
        gas: str | Gas = "100 Tgas",
        wait_until: str = _core.DEFAULT_WAIT,
    ) -> TransactionResult:
        """Send tokens to a contract and invoke its ``ft_on_transfer`` in one go.

        ``register=True`` batches a ``storage_deposit`` for an unregistered
        receiver, exactly like :meth:`ft_transfer` — contracts must be
        storage-registered on the token too.
        """
        value = as_token_amount(amount, self.ft_metadata(token_id))
        actions = self._registration_actions(token_id, receiver_id, register)
        actions.append(ft_transfer_call_action(receiver_id, value, msg, memo, gas))
        return self.send_transaction(token_id, actions, wait_until=wait_until)

    def nft_metadata(self, contract_id: str) -> dict[str, Any]:
        """The collection's NEP-177 metadata, cached like :meth:`ft_metadata`."""
        if contract_id not in self._nft_meta:
            result = self.view(contract_id, "nft_metadata")
            self._nft_meta[contract_id] = cast("dict[str, Any]", result)
        return copy.deepcopy(self._nft_meta[contract_id])

    def nft_token(self, contract_id: str, token_id: str) -> dict[str, Any] | None:
        """One token's on-chain record, or ``None`` if it does not exist."""
        result = self.view(contract_id, "nft_token", {"token_id": token_id})
        return cast("dict[str, Any] | None", result)

    def nft_tokens_for_owner(
        self,
        contract_id: str,
        account_id: str | None = None,
        *,
        from_index: int = 0,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Tokens owned by the account (defaults to the signer's account)."""
        target = _core.default_account_id(self.signer, account_id)
        result = self.view(
            contract_id,
            "nft_tokens_for_owner",
            {"account_id": target, "from_index": str(from_index), "limit": limit},
        )
        return cast("list[dict[str, Any]]", result)

    def nft_transfer(
        self,
        contract_id: str,
        receiver_id: str,
        token_id: str,
        *,
        memo: str | None = None,
        wait_until: str = _core.DEFAULT_WAIT,
    ) -> TransactionResult:
        """Send an NFT (attaches the 1 yoctoNEAR NEP-171 requires)."""
        action = nft_transfer_action(receiver_id, token_id, memo)
        return self.send_transaction(contract_id, [action], wait_until=wait_until)

    # ------------------------------------------------------------------
    # Off-chain signing (NEP-413) and meta-transactions (NEP-366)
    # ------------------------------------------------------------------

    def sign_message(
        self,
        message: str,
        recipient: str,
        *,
        nonce: bytes | None = None,
        callback_url: str | None = None,
        signer: Signer | None = None,
    ) -> SignedMessage:
        """Sign an off-chain NEP-413 message (no gas, nothing touches the chain)."""
        return _nep413_sign(
            _core.require_signer(signer or self.signer), message, recipient, nonce, callback_url
        )

    def sign_delegate(
        self,
        receiver_id: str,
        actions: Sequence[NonDelegateAction],
        *,
        ttl_blocks: int = 600,
        max_block_height: int | None = None,
        nonce: int | None = None,
        signer: Signer | None = None,
    ) -> Action.SignedDelegate:
        """Sign a NEP-366 delegate action for a relayer to submit (user side)."""
        active = _core.require_signer(signer or self.signer)
        if nonce is None:
            nonce = self._fetch_nonce(active, None, "optimistic") + 1
        if max_block_height is None:
            max_block_height = self._final_height() + ttl_blocks
        delegate = DelegateAction(
            sender_id=active.account_id,
            receiver_id=receiver_id,
            actions=list(actions),
            nonce=nonce,
            max_block_height=max_block_height,
            public_key=to_wire_public_key(active.public_key),
        )
        return sign_delegate_action(delegate, active)

    def send_delegate(
        self,
        signed: Action.SignedDelegate | str,
        *,
        wait_until: str = _core.DEFAULT_WAIT,
    ) -> TransactionResult:
        """Submit a user's signed delegate action, paying its gas (relayer side)."""
        if isinstance(signed, str):
            signed = decode_signed_delegate(signed)
        return self.send_transaction(
            signed.delegate_action.sender_id, [signed], wait_until=wait_until
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        if self._owns_transport:
            self._transport.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __repr__(self) -> str:
        who = self.signer.account_id if self.signer else "read-only"
        return f"Near(network={self.network!r}, signer={who!r})"

    # ------------------------------------------------------------------

    def _resolve_tx_nonce(
        self,
        signer: Signer,
        lane: int | None,
        key: str,
        attempt: int,
        *,
        strict_nonce: bool,
        strict_base: int | None,
        can_bootstrap: bool,
    ) -> tuple[int, bool]:
        """Resolve ``(tx_nonce, used_bootstrap)`` for one send attempt."""
        if strict_nonce:
            if strict_base is not None:
                return strict_base + 1, False
            try:
                return self._fetch_nonce(signer, lane, "optimistic") + 1, False
            except (UninitializedAccountError, AccessKeyNotFoundError):
                if can_bootstrap and (boot := self._bootstrap_nonce(signer)) is not None:
                    return boot, True
                raise
        if not attempt and self._nonces.has(key):
            return self._nonces.reserve(key, None), False
        try:
            on_chain = self._fetch_nonce(signer, lane, "optimistic")
        except (UninitializedAccountError, AccessKeyNotFoundError):
            if can_bootstrap and (boot := self._bootstrap_nonce(signer)) is not None:
                return boot, True
            raise
        return self._nonces.reserve(key, on_chain), False

    def _bootstrap_nonce(self, signer: Signer) -> int | None:
        acct = self.account(signer.account_id)
        if acct.state == "uninitialized" and acct.bootstrap_nonce is not None:
            return acct.bootstrap_nonce + 1
        return None

    def _fetch_access_key(
        self, account_id: str, public_key: str, block: int | str | None = None
    ) -> dict[str, Any]:
        try:
            result = self._transport.call(
                "query", _core.access_key_params(account_id, public_key, block)
            )
        except AccessKeyNotFoundError as exc:
            # A structured UNKNOWN_ACCESS_KEY names only the key; restore the account asked about.
            raise AccessKeyNotFoundError(account_id, public_key, data=exc.data) from None
        if isinstance(result, dict) and (error := result.get("error")):
            # nearcore 2.13 instead reports a missing key inside a successful result.
            if "does not exist" in str(error):
                raise AccessKeyNotFoundError(account_id, public_key, data=result)
            raise RpcError(f"Query error: {error}", data=result)
        return cast("dict[str, Any]", result)

    def _fetch_gas_key_nonces(
        self, account_id: str, public_key: str, block: int | str | None
    ) -> list[int]:
        try:
            result = self._transport.call(
                "query", _core.gas_key_nonces_params(account_id, public_key, block)
            )
        except AccessKeyNotFoundError as exc:
            # nearcore's UNKNOWN_GAS_KEY names only the key; restore the account asked about.
            raise AccessKeyNotFoundError(account_id, public_key, data=exc.data) from None
        return _core.nonces_from_result(result)

    def _fetch_nonce(
        self, signer: Signer, gas_key_index: int | None, block: int | str | None = None
    ) -> int:
        """The signer key's current on-chain nonce (of one lane, for a gas key)."""
        account_id, public_key = signer.account_id, str(signer.public_key)
        if gas_key_index is None:
            return int(self._fetch_access_key(account_id, public_key, block)["nonce"])
        nonces = self._fetch_gas_key_nonces(account_id, public_key, block)
        return _core.lane_nonce(nonces, gas_key_index, account_id, public_key)

    def _strict_lock(self, key: str) -> threading.Lock:
        """The lock serializing strict-nonce sends on one key/lane (made on first use)."""
        lock = self._strict_locks.get(key)
        if lock is None:  # setdefault is atomic, so racing threads still share one lock
            lock = self._strict_locks.setdefault(key, threading.Lock())
        return lock

    def _final_height(self) -> int:
        block = self._transport.call("block", {"finality": "final"})
        return int(block["header"]["height"])
