"""nearcore 2.15 & post-quantum parity against a real sandbox:
NEP-655 universal accounts (0u + self-bootstrap + state_init view calls),
NEP-649 seed-derived ML-DSA-65 keys + NEP-413 ML-DSA-65 signing/verification,
and NEP-667 unsigned external contract calls.

Every wire layout here is validated by a live nearcore 2.15.1 node.
"""

from pathlib import Path

import pytest

from near import (
    ContractPanicError,
    ExternalCall,
    Near,
    RpcError,
    UninitializedAccountError,
    UniversalStateInit,
    add_full_access_key,
    add_gas_key,
    create_account,
    deploy_contract,
    derive_deterministic_account_id,
    derive_universal_account_id,
    deterministic_state_init,
    encode_signed_delegate,
    generate_key,
    generate_nonce,
    generate_seed_phrase,
    is_universal_account_id,
    key_from_seed_phrase,
    publish_contract,
    transfer,
    transfer_to_gas_key,
    universal_state_init,
    verify_message,
)
from near.keys import KeyPairSigner

pytestmark = pytest.mark.integration

EXTERNAL_CALL_WASM = Path(__file__).parent.parent / "contracts" / "external_call.wasm"


def _funded(near: Near, name: str, deposit: str = "10 NEAR") -> KeyPairSigner:
    account_id = f"{name}.{near.signer.account_id}"
    key = generate_key()
    near.send_transaction(
        account_id,
        actions=[create_account(), transfer(deposit), add_full_access_key(key.public_key)],
        wait_until="FINAL",
    )
    return KeyPairSigner(account_id=account_id, key_pair=key)


@pytest.fixture(scope="module")
def global_guestbook(near, run_id, guestbook_wasm):
    """A publisher account with guestbook published globally by account ID."""
    signer = _funded(near, f"u215gb-{run_id}", "40 NEAR")
    near.with_signer(signer).send_transaction(
        signer.account_id, [publish_contract(guestbook_wasm)], wait_until="FINAL"
    )
    return signer.account_id


@pytest.fixture(scope="module")
def global_external_call(near, run_id):
    """A publisher account with the NEP-667 test contract published globally."""
    signer = _funded(near, f"u215ec-{run_id}", "20 NEAR")
    near.with_signer(signer).send_transaction(
        signer.account_id,
        [publish_contract(EXTERNAL_CALL_WASM.read_bytes())],
        wait_until="FINAL",
    )
    return signer.account_id


class TestUniversalAccounts:
    """NEP-655 universal accounts (0u): key-only, self-bootstrap, contracts, delegates."""

    def test_ml_dsa_key_only_self_bootstrap(self, near):
        pq = generate_key("ml-dsa-65")
        u_id = derive_universal_account_id(pq.public_key)
        assert is_universal_account_id(u_id)
        assert derive_universal_account_id(pq) == u_id
        assert derive_universal_account_id(pq.public_key.handle) == u_id

        # Pre-fund the 0u account; it exists in the uninitialized state with a bootstrap_nonce.
        near.send(u_id, "5 NEAR", wait_until="FINAL")
        acct = near.account(u_id)
        assert acct.state == "uninitialized"
        assert not acct.is_initialized
        assert acct.bootstrap_nonce is not None

        with pytest.raises(UninitializedAccountError) as exc_info:
            near.access_key(u_id, pq.public_key)
        assert exc_info.value.account_id == u_id

        # Self-signed bootstrap: the 0u account initializes itself with default deposit=ZERO.
        as_u = near.with_signer(KeyPairSigner(u_id, pq))
        as_u.send_transaction(u_id, [universal_state_init(access_keys=[pq.public_key])])

        acct_after = near.account(u_id)
        assert acct_after.is_initialized
        assert acct_after.bootstrap_nonce is None

        assert near.access_key(u_id, pq.public_key).is_full_access

        # Subsequent normal ML-DSA-65 transactions work seamlessly.
        as_u.send(near.signer.account_id, "0.1 NEAR")

    async def test_async_self_bootstrap_and_state_init_view(self, near, anear, global_guestbook):
        pq = generate_key("ml-dsa-65")
        init = UniversalStateInit(
            code=None,
            access_keys=[pq.public_key],
        )
        u_id = derive_universal_account_id(init)
        near.send(u_id, "5 NEAR", wait_until="FINAL")

        as_u = anear.with_signer(KeyPairSigner(u_id, pq))
        await as_u.send_transaction(u_id, [universal_state_init(state_init=init)])
        assert (await anear.account(u_id)).is_initialized

        # Pre-creation view call with universal state_init against a brand-new 0u contract account.
        action = universal_state_init(account_id=global_guestbook, access_keys=[pq.public_key])
        contract_u_id = derive_universal_account_id(action.state_init)
        assert not await anear.account_exists(contract_u_id)

        messages = await anear.view(contract_u_id, "get_messages", state_init=action.state_init)
        assert messages == []

    def test_contract_state_init_view_and_create(self, near, global_guestbook):
        pq = generate_key("ml-dsa-65")
        action = universal_state_init(
            account_id=global_guestbook,
            data={b"seed": b"hello"},
            access_keys=[pq.public_key],
            deposit="1 NEAR",
        )
        u_id = derive_universal_account_id(action.state_init)
        assert not near.account_exists(u_id)

        # Free view call before account creation using universal state_init bytes.
        assert near.view(u_id, "get_messages", state_init=action.state_init) == []

        # Free view call before account creation using NEP-616 deterministic state_init.
        det = deterministic_state_init(account_id=global_guestbook, deposit="1 NEAR")
        det_id = derive_deterministic_account_id(det.state_init)
        assert not near.account_exists(det_id)
        assert near.view(det_id, "get_messages", state_init=det.state_init) == []

        # Now instantiate the 0u contract account on-chain and interact with it.
        near.send_transaction(u_id, [action], wait_until="FINAL")
        assert near.account(u_id).global_contract_account_id == global_guestbook
        # The unused deposit is refunded, so fund the account before it pays for gas.
        near.send(u_id, "1 NEAR", wait_until="FINAL")

        as_u = near.with_signer(KeyPairSigner(u_id, pq))
        as_u.call(u_id, "add_message", {"text": "universal-pq"}, deposit="1 yocto")
        assert any(m["text"] == "universal-pq" for m in near.view(u_id, "get_messages"))

    def test_universal_state_init_in_delegate_action(self, near, unique_id):
        relayer = near
        sender = _funded(near, f"udel-{unique_id}", "10 NEAR")
        pq = generate_key("ml-dsa-65")
        action = universal_state_init(access_keys=[pq.public_key], deposit="1 NEAR")
        u_id = derive_universal_account_id(action.state_init)

        signed = near.with_signer(sender).sign_delegate(u_id, [action])
        relayer.send_delegate(encode_signed_delegate(signed))
        assert near.account(u_id).is_initialized
        assert near.access_key(u_id, pq.public_key).is_full_access

    def test_invalid_universal_state_init_errors_cleanly(self, near):
        # Wrong receiver is rejected at validation time with RpcError.
        pq = generate_key("ml-dsa-65")
        wrong_receiver = derive_universal_account_id(generate_key("ml-dsa-65").public_key)
        with pytest.raises(RpcError):
            near.send_transaction(
                wrong_receiver,
                [universal_state_init(access_keys=[pq.public_key], deposit="1 NEAR")],
            )

        # Malformed raw bytes produce ActionError::MalformedUniversalStateInit (a string variant),
        # exercising BUG-2's string ActionError.kind path on a real 2.15.1 node.
        bad_raw = b"\xff\xff"
        bad_id = derive_universal_account_id(bad_raw)
        with pytest.raises((RpcError, ContractPanicError)) as exc_info:
            near.send_transaction(
                bad_id,
                [universal_state_init(state_init=bad_raw, deposit="1 NEAR")],
            )
        assert "MalformedUniversalStateInit" in str(exc_info.value)


class TestPostQuantumEndToEnd:
    """NEP-649 seed-derived ML-DSA-65 keys: on-chain txs, gas keys, and NEP-413."""

    def test_nep649_seed_phrase_on_chain_and_nep413(self, near, unique_id):
        phrase = generate_seed_phrase(key_type="ml-dsa-65")
        assert len(phrase.split()) == 24
        pq = key_from_seed_phrase(phrase, key_type="ml-dsa-65")

        account_id = f"pq-{unique_id}.{near.signer.account_id}"
        near.send_transaction(
            account_id,
            [
                create_account(),
                transfer("10 NEAR"),
                add_full_access_key(pq.public_key),
            ],
        )

        # Sign V0 and V1 strict_nonce transactions with the seed-derived ML-DSA-65 key.
        as_pq = near.with_signer(KeyPairSigner(account_id, pq))
        as_pq.send(near.signer.account_id, "0.1 NEAR")
        as_pq.send_transaction(
            near.signer.account_id,
            [transfer("0.1 NEAR")],
            strict_nonce=True,
        )

        # Also test ML-DSA-65 gas key on-chain.
        gas_pq = generate_key("ml-dsa-65")
        as_pq.send_transaction(
            account_id,
            [add_gas_key(gas_pq.public_key, 2), transfer_to_gas_key(gas_pq.public_key, "1 NEAR")],
        )
        as_gas_pq = near.with_signer(KeyPairSigner(account_id, gas_pq))
        as_gas_pq.send_transaction(near.signer.account_id, [transfer("0.01 NEAR")], gas_key_index=1)

        # NEP-413 ML-DSA-65 sign + verify + on-chain key ownership check.
        nonce = generate_nonce()
        signed = as_pq.sign_message("Login with PQ key", "myapp.near", nonce=nonce)
        assert verify_message(signed, "Login with PQ key", "myapp.near", nonce)
        assert near.access_key(signed.account_id, signed.public_key).is_full_access


class TestExternalCalls:
    """NEP-667 unsigned external contract calls against nearcore 2.15.1."""

    def test_send_external_call(self, near, sandbox_url, unique_id):
        account_id = f"ecc-{unique_id}.{near.signer.account_id}"
        near.send_transaction(
            account_id,
            [
                create_account(),
                transfer("10 NEAR"),
                deploy_contract(EXTERNAL_CALL_WASM.read_bytes()),
            ],
            wait_until="FINAL",
        )

        # External calls require NO signer — a read-only client can send them.
        with Near(rpc_url=sandbox_url) as anon:
            call = ExternalCall(account_id, b"hello-215")
            result = anon.send_external_call(call)
            assert result.json_value() == "ok"
            assert "accepted" in result.logs
            assert result.transaction_hash is not None

            # Lookup by outcome hash works with the contract as sender_id.
            looked_up = anon.transaction_status(result.transaction_hash, sender_id=account_id)
            assert looked_up.json_value() == "ok"

    async def test_external_call_with_universal_state_init(self, near, anear, global_external_call):
        action = universal_state_init(account_id=global_external_call)
        u_id = derive_universal_account_id(action.state_init)
        near.send(u_id, "5 NEAR", wait_until="FINAL")
        assert not (await anear.account(u_id)).is_initialized

        # Send an unsigned external call carrying the 0u state_init to install + execute atomically.
        call = ExternalCall(u_id, b"bootstrap-ecc", state_init=action.state_init)
        result = await anear.send_external_call(call)
        assert result.json_value() == "ok"
        assert (await anear.account(u_id)).is_initialized
