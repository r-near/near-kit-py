"""Client behavior only a node with a mind of its own can provoke.

A stdlib HTTP server (real sockets, no mocking) answers JSON-RPC from a
reply function — per-method queues, or a node that enforces strict nonces —
and records what it was asked, so the strict nonce retry loop, its per-key
serialization and the error shapes the sandbox never produces can be pinned
down deterministically.
"""

import asyncio
import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import base58
import pytest

import near
from near import (
    AccessKeyNotFoundError,
    AccountNotFoundError,
    AsyncNear,
    ContractPanicError,
    ExternalCall,
    InvalidNonceError,
    MlDsa65KeyPair,
    Near,
    RpcError,
    TransactionExpiredError,
    UniversalStateInit,
    derive_universal_account_id,
    transfer,
    universal_state_init,
)
from near.keys import KeyPairSigner, generate_key
from near.wire import SignedTransaction, SignedTransactionV1

BLOCK = {"result": {"header": {"hash": base58.b58encode(bytes(32)).decode(), "height": 100}}}
UNKNOWN_ACCESS_KEY = {
    "error": {
        "name": "HANDLER_ERROR",
        "cause": {
            "name": "UNKNOWN_ACCESS_KEY",
            "info": {"public_key": "ed25519:k", "block_height": 1},
        },
        "code": -32000,
        "message": "Server error",
        "data": "access key ed25519:k does not exist while viewing",
    }
}


def _sent(tx_hash: str = "tx") -> dict:
    return {
        "result": {
            "status": {"SuccessValue": ""},
            "transaction": {"hash": tx_hash, "nonce_mode": "strict"},
            "transaction_outcome": {
                "id": tx_hash,
                "outcome": {"logs": [], "status": {"SuccessReceiptId": "r1"}},
            },
            "receipts_outcome": [],
        }
    }


SENT = _sent()


def _access_key(nonce: int) -> dict:
    return {"result": {"nonce": nonce, "permission": "FullAccess", "block_height": 1}}


def _invalid_nonce(ak_nonce: int | None) -> dict:
    nonce_info = {"tx_nonce": 0, **({"ak_nonce": ak_nonce} if ak_nonce is not None else {})}
    return {
        "error": {
            "name": "HANDLER_ERROR",
            "cause": {"name": "INVALID_TRANSACTION", "info": {}},
            "code": -32000,
            "message": "Server error",
            "data": {"TxExecutionError": {"InvalidTxError": {"InvalidNonce": nonce_info}}},
        }
    }


def _sent_nonce(params: dict) -> int:
    raw = base64.b64decode(params["signed_tx_base64"])
    if raw[0] == 1:
        return SignedTransactionV1.from_borsh(raw).transaction.nonce.nonce
    return SignedTransaction.from_borsh(raw).transaction.nonce


def _uninitialized_error(account_id: str) -> dict:
    return {
        "error": {
            "name": "HANDLER_ERROR",
            "cause": {
                "name": "UNINITIALIZED_ACCOUNT",
                "info": {"requested_account_id": account_id, "block_height": 100},
            },
            "code": -32000,
            "message": "Server error",
            "data": f"account {account_id} is not initialized",
        }
    }


def _expired_tx() -> dict:
    return {
        "error": {
            "name": "HANDLER_ERROR",
            "cause": {"name": "INVALID_TRANSACTION", "info": {}},
            "code": -32000,
            "message": "Server error",
            "data": {"TxExecutionError": {"InvalidTxError": "Expired"}},
        }
    }


def _uninitialized_account(bootstrap_nonce: int) -> dict:
    return {
        "result": {
            "amount": str(10**24),
            "locked": "0",
            "code_hash": "1" * 32,
            "storage_usage": 0,
            "state": "uninitialized",
            "bootstrap_nonce": bootstrap_nonce,
        }
    }


@pytest.fixture
def rpc_server():
    """Start a JSON-RPC server answering from ``reply(method, params)``; records what it was asked."""
    servers = []

    def start(reply):
        seen: list[tuple[str, dict]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((request["method"], request["params"]))
                answer = reply(request["method"], request["params"])
                body = json.dumps({"jsonrpc": "2.0", "id": request["id"], **answer}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}", seen

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def scripted_node(rpc_server):
    """A node replying per method from a queue (the last reply repeats)."""

    def start(script: dict[str, list[dict]]):
        def reply(method: str, params: dict) -> dict:
            queue = script[method]
            return queue.pop(0) if len(queue) > 1 else queue[0]

        return rpc_server(reply)

    return start


@pytest.fixture
def strict_node(rpc_server):
    """A node enforcing strict nonces: a send lands only at current + 1 (advancing
    the key); anything else is an InvalidNonce naming the current nonce.
    """

    def start(nonce: int):
        state = {"nonce": nonce}
        lock = threading.Lock()

        def reply(method: str, params: dict) -> dict:
            if method == "block":
                return BLOCK
            with lock:
                if method == "query":
                    return _access_key(state["nonce"])
                sent = _sent_nonce(params)
                if sent != state["nonce"] + 1:
                    return _invalid_nonce(state["nonce"])
                state["nonce"] = sent
            return _sent(f"tx{sent}")

        return rpc_server(reply)

    return start


def _signer():
    return KeyPairSigner("alice.sandbox", generate_key())


class TestStrictNonceRecovery:
    """Strict mode wants exactly current + 1, so a nonce miss must resynchronize
    from what the node says — or re-fetch when it says nothing.
    """

    def test_refetches_when_the_node_reports_no_nonce(self, scripted_node):
        url, seen = scripted_node(
            {
                "query": [_access_key(10), _access_key(20)],
                "block": [BLOCK],
                "send_tx": [_invalid_nonce(None), SENT],
            }
        )
        with Near(rpc_url=url, signer=_signer(), retries=0) as near:
            result = near.send_transaction("bob.sandbox", [transfer("1 yocto")], strict_nonce=True)
        assert result.transaction_hash == "tx"
        queries = [params for method, params in seen if method == "query"]
        assert len(queries) == 2  # the second attempt went back to the node
        assert all(q["finality"] == "optimistic" for q in queries)
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [11, 21]

    def test_resumes_from_the_reported_nonce(self, scripted_node):
        url, seen = scripted_node(
            {
                "query": [_access_key(10)],
                "block": [BLOCK],
                "send_tx": [_invalid_nonce(30), SENT],
            }
        )
        with Near(rpc_url=url, signer=_signer(), retries=0) as near:
            near.send_transaction("bob.sandbox", [transfer("1 yocto")], strict_nonce=True)
        assert [m for m, _ in seen].count("query") == 1
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [11, 31]

    async def test_async_refetches_when_the_node_reports_no_nonce(self, scripted_node):
        url, seen = scripted_node(
            {
                "query": [_access_key(10), _access_key(20)],
                "block": [BLOCK],
                "send_tx": [_invalid_nonce(None), SENT],
            }
        )
        async with AsyncNear(rpc_url=url, signer=_signer(), retries=0) as near:
            await near.send_transaction("bob.sandbox", [transfer("1 yocto")], strict_nonce=True)
        assert [m for m, _ in seen].count("query") == 2
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [11, 21]

    async def test_async_resumes_from_the_reported_nonce(self, scripted_node):
        url, seen = scripted_node(
            {
                "query": [_access_key(10)],
                "block": [BLOCK],
                "send_tx": [_invalid_nonce(30), SENT],
            }
        )
        async with AsyncNear(rpc_url=url, signer=_signer(), retries=0) as near:
            await near.send_transaction("bob.sandbox", [transfer("1 yocto")], strict_nonce=True)
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [11, 31]


def _assert_took_turns(results, seen) -> None:
    """Six sends landed on the six nonces after 10, each fetching once: no collision, no retry."""
    assert sorted(r.transaction_hash for r in results) == [f"tx{n}" for n in range(11, 17)]
    assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == list(range(11, 17))
    assert [m for m, _ in seen].count("query") == 6


class TestStrictNonceSerialization:
    """Overlapping strict sends on one key would each fetch the same nonce and
    collide — three of them exhaust the retry budget — so the client runs them
    one at a time per key: every send fetches once and lands on the next nonce.
    """

    def test_threads_take_turns(self, strict_node):
        url, seen = strict_node(nonce=10)
        with (
            Near(rpc_url=url, signer=_signer(), retries=0) as near,
            ThreadPoolExecutor(max_workers=6) as pool,
        ):
            futures = [
                pool.submit(
                    near.send_transaction, "bob.sandbox", [transfer("1 yocto")], strict_nonce=True
                )
                for _ in range(6)
            ]
            results = [future.result() for future in futures]
        _assert_took_turns(results, seen)

    async def test_tasks_take_turns(self, strict_node):
        url, seen = strict_node(nonce=10)
        async with AsyncNear(rpc_url=url, signer=_signer(), retries=0) as near:
            results = await asyncio.gather(
                *(
                    near.send_transaction("bob.sandbox", [transfer("1 yocto")], strict_nonce=True)
                    for _ in range(6)
                )
            )
        _assert_took_turns(results, seen)


class TestStructuredUnknownAccessKey:
    """A structured UNKNOWN_ACCESS_KEY names only the key; the client restores
    the account it asked about (nearcore 2.13 itself reports the miss inside
    the query result, which the sandbox suite covers).
    """

    def test_sync(self, scripted_node):
        url, _ = scripted_node({"query": [UNKNOWN_ACCESS_KEY]})
        with Near(rpc_url=url, retries=0) as near, pytest.raises(AccessKeyNotFoundError) as info:
            near.access_key("alice.sandbox", "ed25519:k")
        assert info.value.account_id == "alice.sandbox"
        assert info.value.public_key == "ed25519:k"
        assert str(info.value) == "Access key ed25519:k not found for alice.sandbox"
        assert info.value.data["cause"]["name"] == "UNKNOWN_ACCESS_KEY"

    async def test_async(self, scripted_node):
        url, _ = scripted_node({"query": [UNKNOWN_ACCESS_KEY]})
        async with AsyncNear(rpc_url=url, retries=0) as near:
            with pytest.raises(AccessKeyNotFoundError) as info:
                await near.access_key("alice.sandbox", "ed25519:k")
        assert info.value.account_id == "alice.sandbox"
        assert info.value.data["cause"]["name"] == "UNKNOWN_ACCESS_KEY"


class TestUniversalBootstrap:
    """Self-signed 0u bootstrap uses ``bootstrap_nonce + 1`` when uninitialized,
    never poisons NonceCache on failure, and falls back to normal keys when initialized.
    """

    def _ua_signer(self, key_pair=None):
        kp = key_pair or generate_key()
        ua_id = derive_universal_account_id(kp)
        return KeyPairSigner(ua_id, kp), universal_state_init(access_keys=[kp])

    @pytest.mark.parametrize("use_pq", [False, True])
    def test_sync_bootstrap_and_followup_fetch(self, rpc_server, use_pq):
        kp = MlDsa65KeyPair(bytes([3] * 32)) if use_pq else generate_key()
        signer, action = self._ua_signer(kp)
        initialized = {"done": False}

        def reply(method: str, params: dict) -> dict:
            if method == "block":
                return BLOCK
            if method == "query":
                if params["request_type"] == "view_access_key":
                    if not initialized["done"]:
                        return _uninitialized_error(signer.account_id)
                    return _access_key(101)
                if params["request_type"] == "view_account":
                    return _uninitialized_account(bootstrap_nonce=100)
            initialized["done"] = True
            return _sent("boot_tx")

        url, seen = rpc_server(reply)
        with Near(rpc_url=url, signer=signer, retries=0) as client:
            res = client.send_transaction(signer.account_id, [action])
            assert res.transaction_hash == "boot_tx"
            # Bootstrap leaves the nonce cache clean; follow-up fetches the installed key nonce.
            client.send_transaction("bob.sandbox", [transfer("1 yocto")])

        sent_nonces = [_sent_nonce(p) for m, p in seen if m == "send_tx"]
        assert sent_nonces == [101, 102]
        query_types = [p["request_type"] for m, p in seen if m == "query"]
        assert query_types == ["view_account", "view_access_key"]

    async def test_async_bootstrap_retries_invalid_nonce_without_poisoning_cache(self, rpc_server):
        signer, action = self._ua_signer()
        send_count = {"n": 0}
        acct_calls = {"n": 0}

        def reply(method: str, params: dict) -> dict:
            if method == "block":
                return BLOCK
            if method == "query":
                if params["request_type"] == "view_access_key":
                    return _uninitialized_error(signer.account_id)
                acct_calls["n"] += 1
                # First bootstrap attempt sees 100, second sees updated 200.
                return _uninitialized_account(bootstrap_nonce=100 if acct_calls["n"] == 1 else 200)
            send_count["n"] += 1
            if send_count["n"] == 1:
                return _invalid_nonce(999)
            return _sent("boot_ok")

        url, seen = rpc_server(reply)
        async with AsyncNear(rpc_url=url, signer=signer, retries=0) as client:
            res = await client.send_transaction(signer.account_id, [action])
            assert res.transaction_hash == "boot_ok"
            # Bootstrap must not poison the nonce cache (installed keys start at h * 1e6 - 1).
            key = f"{signer.account_id}:{signer.public_key}"
            assert not client._nonces.has(key)

        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [101, 201]

    def test_first_send_after_bootstrap_does_not_burn_invalid_nonce(self, rpc_server):
        signer, action = self._ua_signer()
        state = {"initialized": False, "nonce": 9_000_000}

        def reply(method: str, params: dict) -> dict:
            if method == "block":
                return BLOCK
            if method == "query" and params["request_type"] == "view_account":
                if not state["initialized"]:
                    return _uninitialized_account(bootstrap_nonce=7_000_000)
                return {
                    "result": {
                        "amount": "1",
                        "locked": "0",
                        "code_hash": "1" * 32,
                        "storage_usage": 0,
                    }
                }
            if method == "query":
                assert state["initialized"]
                return _access_key(state["nonce"])
            nonce = _sent_nonce(params)
            if not state["initialized"]:
                assert nonce == 7_000_001
                state["initialized"] = True
                return _sent("boot")
            assert nonce == 9_000_001
            state["nonce"] = nonce
            return _sent("followup")

        url, seen = rpc_server(reply)
        with Near(rpc_url=url, signer=signer, retries=0) as client:
            client.send_transaction(signer.account_id, [action])
            client.send_transaction("bob.sandbox", [transfer("1 yocto")])
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [7_000_001, 9_000_001]

    def test_already_initialized_universal_account_uses_access_key(self, rpc_server):
        signer, action = self._ua_signer()

        def reply(method: str, params: dict) -> dict:
            if method == "block":
                return BLOCK
            if method == "query" and params["request_type"] == "view_account":
                return {
                    "result": {
                        "amount": "1",
                        "locked": "0",
                        "code_hash": "1" * 32,
                        "storage_usage": 0,
                    }
                }
            if method == "query":
                assert params["request_type"] == "view_access_key"
                return _access_key(50)
            return _sent("normal_tx")

        url, seen = rpc_server(reply)
        with Near(rpc_url=url, signer=signer, retries=0) as client:
            res = client.send_transaction(signer.account_id, [action])
            assert res.transaction_hash == "normal_tx"
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [51]

    def test_bootstrap_switches_to_access_key_if_initialized_between_retries(self, rpc_server):
        signer, action = self._ua_signer()
        acct_calls = {"n": 0}
        send_calls = {"n": 0}

        def reply(method: str, params: dict) -> dict:
            if method == "block":
                return BLOCK
            if method == "query" and params["request_type"] == "view_account":
                acct_calls["n"] += 1
                if acct_calls["n"] == 1:
                    return _uninitialized_account(bootstrap_nonce=100)
                return {
                    "result": {
                        "amount": "1",
                        "locked": "0",
                        "code_hash": "1" * 32,
                        "storage_usage": 0,
                    }
                }
            if method == "query":
                return _access_key(300)
            send_calls["n"] += 1
            if send_calls["n"] == 1:
                return _invalid_nonce(300)
            return _sent("switched")

        url, seen = rpc_server(reply)
        with Near(rpc_url=url, signer=signer, retries=0) as client:
            res = client.send_transaction(signer.account_id, [action], strict_nonce=True)
            assert res.transaction_hash == "switched"
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [101, 301]

    async def test_bootstrap_on_nonexistent_account_raises_not_found(self, rpc_server):
        signer, action = self._ua_signer()
        not_found = {
            "error": {
                "name": "HANDLER_ERROR",
                "cause": {
                    "name": "UNKNOWN_ACCOUNT",
                    "info": {"requested_account_id": signer.account_id},
                },
                "code": -32000,
                "message": "Server error",
            }
        }
        url, _ = rpc_server(lambda _m, _p: not_found)
        with (
            Near(rpc_url=url, signer=signer, retries=0) as client,
            pytest.raises(AccountNotFoundError),
        ):
            client.send_transaction(signer.account_id, [action])
        async with AsyncNear(rpc_url=url, signer=signer, retries=0) as aclient:
            with pytest.raises(AccountNotFoundError):
                await aclient.send_transaction(signer.account_id, [action])
            # Also verify async already-initialized _bootstrap_nonce returns None.
            assert await aclient._bootstrap_nonce(signer.account_id) is None

    async def test_async_already_initialized_bootstrap_falls_through(self, rpc_server):
        signer, action = self._ua_signer()

        def reply(method: str, params: dict) -> dict:
            if method == "block":
                return BLOCK
            if method == "query" and params["request_type"] == "view_account":
                return {
                    "result": {
                        "amount": "1",
                        "locked": "0",
                        "code_hash": "1" * 32,
                        "storage_usage": 0,
                    }
                }
            if method == "query":
                return _access_key(50)
            return _sent("async_normal")

        url, seen = rpc_server(reply)
        async with AsyncNear(rpc_url=url, signer=signer, retries=0) as client:
            res = await client.send_transaction(signer.account_id, [action])
            assert res.transaction_hash == "async_normal"
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [51]


class TestExplicitNonceAndExpiryRetry:
    def test_sync_explicit_nonce_bypasses_cache_and_does_not_retry_nonce(self, scripted_node):
        url, seen = scripted_node({"block": [BLOCK], "send_tx": [_sent("ok"), _invalid_nonce(50)]})
        signer = _signer()
        with Near(rpc_url=url, signer=signer, retries=0) as client:
            res = client.send_transaction("bob.sandbox", [transfer("1 yocto")], nonce=77)
            assert res.transaction_hash == "ok"
            assert not client._nonces.has(f"{signer.account_id}:{signer.public_key}")
            with pytest.raises(InvalidNonceError):
                client.send_transaction("bob.sandbox", [transfer("1 yocto")], nonce=77)
        assert [m for m, _ in seen].count("query") == 0
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [77, 77]

    async def test_async_explicit_nonce_retries_expired_with_same_nonce(self, scripted_node):
        block2 = {
            "result": {
                "header": {"hash": base58.b58encode(bytes([2] * 32)).decode(), "height": 101}
            }
        }
        url, seen = scripted_node(
            {"block": [BLOCK, block2], "send_tx": [_expired_tx(), _sent("ok")]}
        )
        async with AsyncNear(rpc_url=url, signer=_signer(), retries=0) as client:
            res = await client.send_transaction("bob.sandbox", [transfer("1 yocto")], nonce=42)
            assert res.transaction_hash == "ok"
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [42, 42]
        assert [m for m, _ in seen].count("block") == 2

    async def test_async_explicit_nonce_does_not_retry_invalid_nonce(self, scripted_node):
        url, seen = scripted_node({"block": [BLOCK], "send_tx": [_invalid_nonce(50)]})
        async with AsyncNear(rpc_url=url, signer=_signer(), retries=0) as client:
            with pytest.raises(InvalidNonceError):
                await client.send_transaction("bob.sandbox", [transfer("1 yocto")], nonce=12)
        assert [_sent_nonce(p) for m, p in seen if m == "send_tx"] == [12]

    def test_sync_monotonic_retries_expired_transaction(self, scripted_node):
        block2 = {
            "result": {
                "header": {"hash": base58.b58encode(bytes([9] * 32)).decode(), "height": 101}
            }
        }
        url, seen = scripted_node(
            {
                "query": [_access_key(10)],
                "block": [BLOCK, block2],
                "send_tx": [_expired_tx(), _sent("recovered")],
            }
        )
        with Near(rpc_url=url, signer=_signer(), retries=0) as client:
            res = client.send_transaction("bob.sandbox", [transfer("1 yocto")])
            assert res.transaction_hash == "recovered"
        assert [m for m, _ in seen].count("send_tx") == 2

    async def test_async_expired_exhausts_retries(self, scripted_node):
        url, seen = scripted_node(
            {"query": [_access_key(10)], "block": [BLOCK], "send_tx": [_expired_tx()]}
        )
        async with AsyncNear(rpc_url=url, signer=_signer(), retries=0) as client:
            with pytest.raises(TransactionExpiredError):
                await client.send_transaction("bob.sandbox", [transfer("1 yocto")])
        assert [m for m, _ in seen].count("send_tx") == 3


class TestExternalCallsAndViewStateInit:
    def test_sync_and_async_send_external_call_no_signer(self, scripted_node):
        ecc_result = {
            "result": {
                "status": {"SuccessValue": base64.b64encode(b'"pong"').decode()},
                "transaction": {
                    "kind": "external_call",
                    "contract_id": "app.sandbox",
                    "transaction_id": "eccTxId1",
                },
                "receipts_outcome": [],
            }
        }
        url, seen = scripted_node({"send_tx": [ecc_result]})
        call = ExternalCall("app.sandbox", b'{"ping":1}')
        with Near(rpc_url=url, retries=0) as client:
            res = client.send_external_call(call)
            assert res.transaction_hash == "eccTxId1"
            assert res.json_value() == "pong"
            assert client.send_external_call(call, wait_until="NONE").transaction_hash == "eccTxId1"
            with pytest.raises(TypeError, match="ExternalCall"):
                client.send_external_call(call.to_bytes())  # type: ignore[arg-type]
        assert seen[0] == (
            "send_tx",
            {"external_call_base64": call.to_base64(), "wait_until": "EXECUTED_OPTIMISTIC"},
        )

    async def test_async_send_external_call_and_failure_handling(self, scripted_node):
        failure_result = {
            "result": {
                "status": {"Failure": {"ActionError": {"kind": "MalformedUniversalStateInit"}}},
                "transaction": {"kind": "external_call", "transaction_id": "eccFail"},
                "receipts_outcome": [],
            }
        }
        url, _ = scripted_node({"send_tx": [failure_result]})
        call = ExternalCall("app.sandbox", b"\x01")
        async with AsyncNear(rpc_url=url, retries=0) as client:
            with pytest.raises(ContractPanicError, match="MalformedUniversalStateInit"):
                await client.send_external_call(call)
            # wait_until="NONE" skips raise_for_execution_failure.
            raw_res = await client.send_external_call(call, wait_until="NONE")
            assert raw_res.transaction_hash == "eccFail"
            with pytest.raises(TypeError, match="ExternalCall"):
                await client.send_external_call(call.to_bytes())  # type: ignore[arg-type]

    async def test_send_external_call_never_auto_retries_on_timeout(self, scripted_node):
        timeout_err = {
            "error": {
                "name": "HANDLER_ERROR",
                "cause": {"name": "TIMEOUT_ERROR", "info": {}},
                "code": -32000,
                "message": "Timeout",
            }
        }
        url, seen = scripted_node({"send_tx": [timeout_err]})
        call = ExternalCall("app.sandbox", b"ping")
        with Near(rpc_url=url, retries=4) as client:
            client._transport.retry_initial_delay = 0.0
            with pytest.raises(RpcError):
                client.send_external_call(call)
        async with AsyncNear(rpc_url=url, retries=4) as client:
            client._transport.retry_initial_delay = 0.0
            with pytest.raises(RpcError):
                await client.send_external_call(call)
        assert [m for m, _ in seen if m == "send_tx"] == ["send_tx", "send_tx"]

    async def test_view_with_state_init_sync_async_and_module(self, scripted_node):
        view_reply = {"result": {"result": list(b'{"ok":true}'), "logs": []}}
        url, seen = scripted_node({"query": [view_reply]})
        usi = UniversalStateInit(access_keys=[generate_key().public_key])
        expected_si = {"universal": base64.b64encode(usi.to_borsh()).decode()}

        assert near.view("0u...", "check", rpc_url=url, state_init=usi) == {"ok": True}
        async with AsyncNear(rpc_url=url, retries=0) as client:
            assert await client.view("0u...", "check", state_init=usi) == {"ok": True}

        queries = [p for m, p in seen if m == "query"]
        assert len(queries) == 2
        assert all(q["state_init"] == expected_si for q in queries)


class TestClientHardening:
    def test_sync_with_signer_close_does_not_close_parent(self, scripted_node):
        url, _ = scripted_node({"block": [BLOCK]})
        with Near(rpc_url=url, signer=_signer(), retries=0) as parent:
            with parent.with_signer(KeyPairSigner("bob.sandbox", generate_key())) as scoped:
                assert scoped.rpc("block", {"finality": "final"})["header"]["height"] == 100
            # Parent pool is still open after scoped clone exited.
            assert parent.rpc("block", {"finality": "final"})["header"]["height"] == 100

    async def test_async_with_signer_close_does_not_close_parent(self, scripted_node):
        url, _ = scripted_node({"block": [BLOCK]})
        async with AsyncNear(rpc_url=url, signer=_signer(), retries=0) as parent:
            async with parent.with_signer(KeyPairSigner("bob.sandbox", generate_key())) as scoped:
                assert (await scoped.rpc("block", {"finality": "final"}))["header"]["height"] == 100
            assert (await parent.rpc("block", {"finality": "final"}))["header"]["height"] == 100

    async def test_nft_metadata_returns_defensive_copy(self, scripted_node):
        meta_reply = {
            "result": {"result": list(b'{"name":"Original","extra":{"k":1}}'), "logs": []}
        }
        url, _ = scripted_node({"query": [meta_reply]})
        with Near(rpc_url=url, retries=0) as client:
            m1 = client.nft_metadata("nft.sandbox")
            m1["name"] = "TAMPERED"
            m1["extra"]["k"] = 999
            m2 = client.nft_metadata("nft.sandbox")
            assert m2 == {"name": "Original", "extra": {"k": 1}}
        async with AsyncNear(rpc_url=url, retries=0) as aclient:
            am1 = await aclient.nft_metadata("nft.sandbox")
            am1["name"] = "TAMPERED"
            assert (await aclient.nft_metadata("nft.sandbox"))["name"] == "Original"

    async def test_access_key_defaults_optimistic_and_accepts_block(self, scripted_node):
        url, seen = scripted_node({"query": [_access_key(7)]})
        with Near(rpc_url=url, retries=0) as client:
            assert client.access_key("alice.sandbox", "ed25519:k").nonce == 7
            assert client.access_key("alice.sandbox", "ed25519:k", block="final").nonce == 7
        async with AsyncNear(rpc_url=url, retries=0) as aclient:
            assert (await aclient.access_key("alice.sandbox", "ed25519:k")).nonce == 7
            assert (await aclient.access_key("alice.sandbox", "ed25519:k", block=55)).nonce == 7

        queries = [p for m, p in seen if m == "query"]
        assert queries[0]["finality"] == "optimistic"
        assert queries[1]["finality"] == "final"
        assert queries[2]["finality"] == "optimistic"
        assert queries[3]["block_id"] == 55
