"""JSON-RPC transports (sync + async) and NEAR error classification.

The transports are thin: build the JSON-RPC envelope, retry transient
failures with exponential backoff, and route every error payload through
:func:`classify_rpc_error` so callers only ever see typed ``NearError``s.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from typing import Any

import httpx

from .errors import (
    AccessKeyNotFoundError,
    AccountNotFoundError,
    ContractNotFoundError,
    InsufficientBalanceError,
    InvalidAccountIdError,
    InvalidNonceError,
    NearError,
    RpcError,
    TransactionExpiredError,
    UninitializedAccountError,
)
from .units import Amount

__all__ = [
    "NETWORK_RPC_URLS",
    "AsyncRpcTransport",
    "RpcTransport",
    "classify_rpc_error",
    "raise_for_execution_failure",
]

NETWORK_RPC_URLS = {
    "mainnet": "https://rpc.mainnet.near.org",
    "testnet": "https://rpc.testnet.near.org",
    "localnet": "http://localhost:3030",
    "sandbox": "http://localhost:3030",
}

_RETRYABLE_STATUS = frozenset({408, 429, 503})
_RETRYABLE_CAUSES = frozenset(
    {"TIMEOUT_ERROR", "NO_SYNCED_BLOCKS", "NOT_SYNCED_YET", "INTERNAL_ERROR"}
)
_RETRYABLE_INVALID_TX: tuple[tuple[str, str, str], ...] = (
    (
        "ExternalCallChunkShareReached",
        "EXTERNAL_CALL_CHUNK_SHARE_REACHED",
        "External call chunk share reached",
    ),
    ("ShardCongested", "SHARD_CONGESTED", "Shard congested"),
    ("ShardStuck", "SHARD_STUCK", "Shard stuck"),
)

_request_ids = itertools.count(1)


def _is_retryable_status(status_code: int) -> bool:
    return status_code in _RETRYABLE_STATUS or status_code >= 500


def classify_rpc_error(error: dict[str, Any], status_code: int | None = None) -> NearError:
    """Convert a NEAR JSON-RPC error payload into a typed exception (returned, not raised)."""
    raw_cause = error.get("cause")
    cause = raw_cause if isinstance(raw_cause, dict) else {}
    cause_name = str(cause.get("name") or error.get("name") or "UNKNOWN")
    raw_info = cause.get("info")
    info = raw_info if isinstance(raw_info, dict) else {}
    message = error.get("message") or "RPC error"
    data = error.get("data")

    if (query_err := _classify_query_error(cause_name, info, error)) is not None:
        return query_err

    if cause_name == "INVALID_TRANSACTION" and isinstance(data, dict):
        tx_error = data.get("TxExecutionError") or data
        invalid_tx = tx_error.get("InvalidTxError") if isinstance(tx_error, dict) else None
        if invalid_tx == "Expired":
            return TransactionExpiredError(data=error)
        if isinstance(invalid_tx, dict) and (typed := _classify_invalid_tx(invalid_tx, error)):
            return typed

    retryable = cause_name in _RETRYABLE_CAUSES or (
        status_code is not None and _is_retryable_status(status_code)
    )
    detail = (
        info.get("error")
        if cause_name in ("INVALID_STATE_INIT", "EXTERNAL_CALL_REFUSED")
        and info.get("error") is not None
        else None
    )
    full_message = (
        f"RPC error [{cause_name}]: {message}: {detail}"
        if detail is not None
        else f"RPC error [{cause_name}]: {message}"
    )
    rpc_error = RpcError(full_message, retryable=retryable, data=error)
    rpc_error.code = cause_name
    return rpc_error


def _classify_query_error(
    cause_name: str, info: dict[str, Any], error: dict[str, Any]
) -> NearError | None:
    """The typed query errors a ``query`` can return, or ``None``."""
    if cause_name == "UNKNOWN_ACCOUNT":
        return AccountNotFoundError(str(info.get("requested_account_id", "unknown")), data=error)
    if cause_name == "UNINITIALIZED_ACCOUNT":
        return UninitializedAccountError(
            str(info.get("requested_account_id", "unknown")), data=error
        )
    if cause_name == "INVALID_ACCOUNT":
        return InvalidAccountIdError(str(info.get("requested_account_id", "unknown")), data=error)
    if cause_name in ("UNKNOWN_ACCESS_KEY", "UNKNOWN_GAS_KEY"):
        # The node names only the key here; clients re-raise with the account they asked about.
        return AccessKeyNotFoundError(None, str(info.get("public_key", "unknown")), data=error)
    if cause_name == "NO_CONTRACT_CODE":
        return ContractNotFoundError(
            f"account {info.get('contract_account_id', 'unknown')}", data=error
        )
    if cause_name == "NO_GLOBAL_CONTRACT_CODE":
        return ContractNotFoundError(_global_contract_label(info.get("identifier")), data=error)
    return None


def _global_contract_label(identifier: Any) -> str:
    """``{"hash": ...}`` / ``{"account_id": ...}`` (nearcore's JSON) as readable text."""
    if isinstance(identifier, dict) and len(identifier) == 1:
        kind, value = next(iter(identifier.items()))
        return f"global contract {kind} {value}"
    return f"global contract {identifier}"


def _format_variant(value: Any) -> str:
    """Render a serde externally-tagged enum variant (str or single-key dict) concisely."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and value:
        name, details = next(iter(value.items()))
        if isinstance(details, dict) and details:
            formatted = ", ".join(f"{k}: {v}" for k, v in details.items())
            return f"{name} ({formatted})"
        return str(name)
    return str(value)


def _classify_invalid_tx(invalid_tx: dict[str, Any], error: dict[str, Any]) -> NearError | None:
    """The typed ``InvalidTxError`` variants of a rejected ``send_tx``, or ``None``.

    Anything else (``InvalidSignature``, ``InvalidNonceIndex``, ...) stays a
    plain ``RpcError`` carrying the ``INVALID_TRANSACTION`` code.
    """
    if isinstance(invalid_tx.get("InvalidNonce"), dict):
        nonce_info = invalid_tx["InvalidNonce"]
        return InvalidNonceError(
            f"Invalid nonce: tx nonce {nonce_info.get('tx_nonce')} vs "
            f"access key nonce {nonce_info.get('ak_nonce')}",
            ak_nonce=nonce_info.get("ak_nonce"),
            data=error,
        )
    if (balance_err := _classify_balance_tx_error(invalid_tx, error)) is not None:
        return balance_err
    if "Expired" in invalid_tx:
        return TransactionExpiredError(data=error)
    if isinstance(contract_info := invalid_tx.get("ContractNotFound"), dict):
        return ContractNotFoundError(
            f"account {contract_info.get('contract_id', 'unknown')}", data=error
        )
    for variant, code, label in _RETRYABLE_INVALID_TX:
        if variant in invalid_tx:
            rpc_err = RpcError(f"{label}: {invalid_tx[variant]}", retryable=True, data=error)
            rpc_err.code = code
            return rpc_err
    if (validation := invalid_tx.get("ActionsValidation")) is not None:
        rpc_err = RpcError(
            f"Invalid transaction actions: {_format_variant(validation)}",
            retryable=False,
            data=error,
        )
        rpc_err.code = "INVALID_TRANSACTION"
        return rpc_err
    return None


def _classify_balance_tx_error(
    invalid_tx: dict[str, Any], error: dict[str, Any]
) -> InsufficientBalanceError | None:
    for key in ("NotEnoughBalance", "NotEnoughBalanceForDeposit"):
        if isinstance(balance_info := invalid_tx.get(key), dict):
            return _insufficient_balance(balance_info, str(balance_info.get("signer_id")), error)
    if isinstance(balance_info := invalid_tx.get("NotEnoughGasKeyBalance"), dict):
        # The signing gas key's own prepaid balance could not cover the gas.
        return _insufficient_balance(
            balance_info, f"the gas key of {balance_info.get('signer_id')}", error
        )
    return None


def _insufficient_balance(
    balance_info: dict[str, Any], subject: str, error: dict[str, Any]
) -> InsufficientBalanceError:
    required = balance_info.get("cost")
    available = balance_info.get("balance")
    return InsufficientBalanceError(
        f"Not enough balance: {subject} has "
        f"{Amount.yocto(int(available)) if available is not None else '?'}, needs "
        f"{Amount.yocto(int(required)) if required is not None else '?'}",
        required=int(required) if required is not None else None,
        available=int(available) if available is not None else None,
        data=error,
    )


def raise_for_execution_failure(result: dict[str, Any]) -> None:
    """Raise :class:`ContractPanicError` if any outcome in a tx result failed."""
    from .errors import ContractPanicError

    outcomes = [result.get("transaction_outcome"), *result.get("receipts_outcome", [])]
    status = result.get("status")
    failures = [o for o in outcomes if isinstance(o, dict) and _failure_of(o.get("outcome", {}))]
    if not failures and not (isinstance(status, dict) and "Failure" in status):
        return

    failure: dict[str, Any] = (
        _failure_of(failures[0]["outcome"]) or {} if failures else status["Failure"]  # type: ignore[index]
    )
    panic = _extract_panic(failure) or _summarize_failure(failure)
    logs: list[str] = []
    for outcome in outcomes:
        if isinstance(outcome, dict):
            logs.extend(outcome.get("outcome", {}).get("logs", []))
    receipt_id = failures[0].get("id") if failures else None
    raise ContractPanicError(panic, logs=logs, receipt_id=receipt_id, data=result)


def _failure_of(outcome: dict[str, Any]) -> dict[str, Any] | None:
    status = outcome.get("status")
    if isinstance(status, dict) and isinstance(status.get("Failure"), dict):
        return dict(status["Failure"])
    return None


def _action_error_kind(failure: dict[str, Any]) -> Any:
    action_error = failure.get("ActionError")
    return action_error.get("kind") if isinstance(action_error, dict) else None


def _extract_panic(failure: dict[str, Any]) -> str | None:
    kind = _action_error_kind(failure)
    fn_error = (kind.get("FunctionCallError") if isinstance(kind, dict) else None) or failure.get(
        "FunctionCallError"
    )
    if not isinstance(fn_error, dict):
        return None
    for key in ("ExecutionError", "HostError"):
        value = fn_error.get(key)
        if isinstance(value, str):
            return value
    return str(fn_error)


def _summarize_failure(failure: dict[str, Any]) -> str:
    kind = _action_error_kind(failure)
    if isinstance(kind, str) or (isinstance(kind, dict) and kind):
        return _format_variant(kind)
    return str(failure)


class _TransportBase:
    def __init__(
        self,
        rpc_url: str,
        *,
        timeout: float = 30.0,
        retries: int = 4,
        retry_initial_delay: float = 1.0,
    ) -> None:
        self.rpc_url = rpc_url
        self.timeout = timeout
        self.retries = retries
        self.retry_initial_delay = retry_initial_delay

    def _body(self, method: str, params: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": str(next(_request_ids)), "method": method, "params": params}

    def _handle(self, response: httpx.Response, method: str) -> Any:
        retryable_status = _is_retryable_status(response.status_code)
        try:
            payload = response.json()
        except ValueError as exc:
            raise RpcError(
                f"Non-JSON response from {self.rpc_url} (HTTP {response.status_code})",
                method=method,
                retryable=retryable_status,
            ) from exc
        if not isinstance(payload, dict):
            raise RpcError(
                f"Malformed JSON-RPC response from {self.rpc_url} (HTTP {response.status_code})",
                method=method,
                retryable=retryable_status,
                data=payload,
            )
        if err_payload := payload.get("error"):
            if isinstance(err_payload, dict):
                err = classify_rpc_error(err_payload, response.status_code)
                if isinstance(err, RpcError):
                    err.method = method
                raise err
            raise RpcError(
                f"RPC error from {self.rpc_url} (HTTP {response.status_code}): {err_payload}",
                method=method,
                retryable=retryable_status,
                data=payload,
            )
        if response.status_code >= 400:
            raise RpcError(
                f"HTTP {response.status_code} response from {self.rpc_url}",
                method=method,
                retryable=retryable_status,
                data=payload,
            )
        return payload.get("result")


class RpcTransport(_TransportBase):
    """Synchronous JSON-RPC transport over a pooled httpx client."""

    def __init__(self, rpc_url: str, **kwargs: Any) -> None:
        super().__init__(rpc_url, **kwargs)
        self._client = httpx.Client(timeout=self.timeout)

    def call(self, method: str, params: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(self.retry_initial_delay * 2 ** (attempt - 1))
            try:
                response = self._client.post(self.rpc_url, json=self._body(method, params))
                return self._handle(response, method)
            except httpx.HTTPError as exc:
                last_error = RpcError(f"RPC request failed: {exc}", method=method, retryable=True)
            except RpcError as exc:
                if not exc.retryable:
                    raise
                last_error = exc
        raise last_error  # type: ignore[misc]

    def close(self) -> None:
        self._client.close()


class AsyncRpcTransport(_TransportBase):
    """Asynchronous JSON-RPC transport over a pooled httpx client."""

    def __init__(self, rpc_url: str, **kwargs: Any) -> None:
        super().__init__(rpc_url, **kwargs)
        self._client = httpx.AsyncClient(timeout=self.timeout)

    async def call(self, method: str, params: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            if attempt:
                await asyncio.sleep(self.retry_initial_delay * 2 ** (attempt - 1))
            try:
                response = await self._client.post(self.rpc_url, json=self._body(method, params))
                return self._handle(response, method)
            except httpx.HTTPError as exc:
                last_error = RpcError(f"RPC request failed: {exc}", method=method, retryable=True)
            except RpcError as exc:
                if not exc.retryable:
                    raise
                last_error = exc
        raise last_error  # type: ignore[misc]

    async def aclose(self) -> None:
        await self._client.aclose()
