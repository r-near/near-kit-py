import base64
import time

import base58
import pytest

from near.errors import InvalidKeyError
from near.keys import KeyPairSigner, KeyType, MlDsa65KeyPair, PublicKey, generate_key
from near.nep413 import SignedMessage, generate_nonce, nep413_hash, sign_message, verify_message
from near.testing import sandbox_signer


def _signer():
    return sandbox_signer("test.near", seed="test")


def _ml_dsa_signer():
    return KeyPairSigner("pq.near", MlDsa65KeyPair(b"\x07" * 32))


class _Secp256k1StubSigner:
    account_id = "secp.near"
    public_key = PublicKey(KeyType.SECP256K1, bytes(range(64)))

    def sign(self, message: bytes) -> bytes:
        return bytes(65)


# Golden vectors generated once with near-kit-ts (Ed25519KeyPair.signNep413Message),
# key = nearcore test-seed "test", nonce = bytes(range(32)). These prove byte-level
# interop with the TS implementation — the chain never sees NEP-413 payloads, so
# this is the only external oracle.
GOLDEN_NONCE = bytes(range(32))
GOLDEN_BASIC_SIG = (
    "7dK4FGg2H5hivvjklYoU8Xs7ZiBcMXrZenjsJTfIFDes0O+nc3brE2c1oSquISc4BHU5DU+qAKgJ+KOo6OAeAg=="
)
GOLDEN_CALLBACK_SIG = (
    "U6Bb6JdJmZn/kq9Wdz9wxUaafwcwirdaAHLQhv7aEGiz1uNtMzQpgxICYrQjFbQXVegJa6MZWnCs1W9cP2meDA=="
)


class TestGoldenVectors:
    def test_matches_near_kit_ts(self):
        signed = sign_message(_signer(), "Hello NEAR", "app.near", nonce=GOLDEN_NONCE)
        assert signed.public_key == "ed25519:DcA2MzgpJbrUATQLLceocVckhhAqrkingax4oJ9kZ847"
        assert signed.signature == GOLDEN_BASIC_SIG

    def test_matches_near_kit_ts_with_callback(self):
        signed = sign_message(
            _signer(),
            "Hello NEAR",
            "app.near",
            nonce=GOLDEN_NONCE,
            callback_url="https://example.com/cb",
        )
        assert signed.signature == GOLDEN_CALLBACK_SIG


class TestSignVerify:
    def test_round_trip(self):
        nonce = generate_nonce()
        signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        assert verify_message(signed, "login", "app.near", nonce)

    def test_tampered_message_fails(self):
        nonce = generate_nonce()
        signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        assert not verify_message(signed, "l0gin", "app.near", nonce)

    def test_wrong_recipient_fails(self):
        nonce = generate_nonce()
        signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        assert not verify_message(signed, "login", "evil.near", nonce)

    def test_wrong_key_fails(self):
        nonce = generate_nonce()
        signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        impostor = SignedMessage(
            account_id=signed.account_id,
            public_key=str(generate_key().public_key),
            signature=signed.signature,
        )
        assert not verify_message(impostor, "login", "app.near", nonce)

    def test_expired_nonce_fails(self):
        old = (int(time.time() * 1000) - 10 * 60 * 1000).to_bytes(8, "big") + bytes(24)
        signed = sign_message(_signer(), "login", "app.near", nonce=old)
        assert not verify_message(signed, "login", "app.near", old)
        # Opting out of expiry accepts it.
        assert verify_message(signed, "login", "app.near", old, max_age_ms=None)

    def test_future_nonce_within_clock_skew_accepted(self):
        future = (int(time.time() * 1000) + 10_000).to_bytes(8, "big") + bytes(24)
        signed = sign_message(_signer(), "login", "app.near", nonce=future)
        assert verify_message(signed, "login", "app.near", future)

    def test_future_nonce_beyond_clock_skew_fails(self):
        future = (int(time.time() * 1000) + 60_000).to_bytes(8, "big") + bytes(24)
        signed = sign_message(_signer(), "login", "app.near", nonce=future)
        assert not verify_message(signed, "login", "app.near", future)
        assert verify_message(signed, "login", "app.near", future, max_age_ms=None)

    def test_generated_nonce_shape(self):
        nonce = generate_nonce()
        assert len(nonce) == 32
        timestamp = int.from_bytes(nonce[:8], "big")
        assert abs(timestamp - time.time() * 1000) < 5000

    def test_signature_is_base64(self):
        signed = sign_message(_signer(), "x", "y.near")
        assert len(base64.b64decode(signed.signature)) == 64

    def test_ed25519_prefixed_and_unprefixed_base58_signatures(self):
        nonce = generate_nonce()
        signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        raw_sig = base64.b64decode(signed.signature)
        b58_sig = base58.b58encode(raw_sig).decode()

        prefixed = signed.model_copy(update={"signature": f"ed25519:{b58_sig}"})
        unprefixed = signed.model_copy(update={"signature": b58_sig})
        assert verify_message(prefixed, "login", "app.near", nonce)
        assert verify_message(unprefixed, "login", "app.near", nonce)


class TestMlDsa65Nep413:
    def test_round_trip(self):
        nonce = generate_nonce()
        signed = sign_message(
            _ml_dsa_signer(),
            "login with pq",
            "app.near",
            nonce=nonce,
            callback_url="https://example.com/cb",
        )
        assert signed.public_key.startswith("ml-dsa-65:")
        assert len(base64.b64decode(signed.signature, validate=True)) == 3309
        assert verify_message(
            signed,
            "login with pq",
            "app.near",
            nonce,
            callback_url="https://example.com/cb",
        )

    def test_prefixed_and_unprefixed_base58_signatures(self):
        nonce = generate_nonce()
        signed = sign_message(_ml_dsa_signer(), "login", "app.near", nonce=nonce)
        raw_sig = base64.b64decode(signed.signature, validate=True)
        b58_sig = base58.b58encode(raw_sig).decode()

        prefixed = signed.model_copy(update={"signature": f"ml-dsa-65:{b58_sig}"})
        unprefixed = signed.model_copy(update={"signature": b58_sig})
        assert verify_message(prefixed, "login", "app.near", nonce)
        assert verify_message(unprefixed, "login", "app.near", nonce)

    def test_tampered_message_recipient_nonce_and_key_fail(self):
        nonce = generate_nonce()
        signed = sign_message(_ml_dsa_signer(), "login", "app.near", nonce=nonce)
        other_nonce = generate_nonce()
        other_key = MlDsa65KeyPair(b"\x08" * 32).public_key

        assert not verify_message(signed, "tampered", "app.near", nonce)
        assert not verify_message(signed, "login", "evil.near", nonce)
        assert not verify_message(signed, "login", "app.near", other_nonce)
        assert not verify_message(
            signed.model_copy(update={"public_key": str(other_key)}),
            "login",
            "app.near",
            nonce,
        )

    def test_mismatched_prefix_rejected(self):
        nonce = generate_nonce()
        ed_signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        ed_b58 = base58.b58encode(base64.b64decode(ed_signed.signature)).decode()
        pq_signed = sign_message(_ml_dsa_signer(), "login", "app.near", nonce=nonce)
        pq_b58 = base58.b58encode(base64.b64decode(pq_signed.signature)).decode()

        assert not verify_message(
            ed_signed.model_copy(update={"signature": f"ml-dsa-65:{ed_b58}"}),
            "login",
            "app.near",
            nonce,
        )
        assert not verify_message(
            pq_signed.model_copy(update={"signature": f"ed25519:{pq_b58}"}),
            "login",
            "app.near",
            nonce,
        )
        assert not verify_message(
            pq_signed.model_copy(update={"signature": f"ml-dsa-65:{pq_signed.signature}"}),
            "login",
            "app.near",
            nonce,
        )

    def test_hash_handle_public_key_rejected(self):
        nonce = generate_nonce()
        signer = _ml_dsa_signer()
        signed = sign_message(signer, "login", "app.near", nonce=nonce)
        with_handle = signed.model_copy(update={"public_key": signer.public_key.handle})
        assert with_handle.public_key.startswith("ml-dsa-65-hash:")
        assert not verify_message(with_handle, "login", "app.near", nonce)


class TestValidation:
    def test_nonce_must_be_32_bytes(self):
        with pytest.raises(ValueError, match="32 bytes"):
            nep413_hash("hi", "app.near", b"short-nonce")

    def test_secp256k1_signer_rejected(self):
        with pytest.raises(
            InvalidKeyError,
            match="NEP-413 signing requires an ed25519 or ml-dsa-65 key",
        ):
            sign_message(_Secp256k1StubSigner(), "hi", "app.near")

    def test_verify_secp256k1_public_key_is_false(self):
        nonce = generate_nonce()
        signed = SignedMessage(
            account_id="secp.near",
            public_key=str(PublicKey(KeyType.SECP256K1, bytes(range(64)))),
            signature=base64.b64encode(bytes(65)).decode(),
        )
        assert not verify_message(signed, "login", "app.near", nonce)

    def test_verify_malformed_key_is_false(self):
        nonce = generate_nonce()
        signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        mangled = SignedMessage(
            account_id=signed.account_id,
            public_key="ed25519:0000",  # invalid base58
            signature=signed.signature,
        )
        assert not verify_message(mangled, "login", "app.near", nonce)

    def test_verify_malformed_signature_is_false(self):
        nonce = generate_nonce()
        signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        for bad_sig in (
            "",
            "x",
            f"!!!{signed.signature}",
            f"!!!$$${signed.signature}   ###",
            f" {signed.signature}",
            f"{signed.signature}\n",
            "ed25519:",
            "ed25519:" + "1" * 89,
            "ed25519:0000",
            base64.b64encode(bytes(32)).decode(),
        ):
            mangled = signed.model_copy(update={"signature": bad_sig})
            assert not verify_message(mangled, "login", "app.near", nonce)

    def test_verify_ml_dsa_65_overlong_base58_rejected(self):
        nonce = generate_nonce()
        signed = sign_message(_ml_dsa_signer(), "login", "app.near", nonce=nonce)
        overlong = signed.model_copy(update={"signature": "ml-dsa-65:" + "1" * 4520})
        assert not verify_message(overlong, "login", "app.near", nonce)

    def test_verify_wrong_nonce_length_is_false(self):
        nonce = generate_nonce()
        signed = sign_message(_signer(), "login", "app.near", nonce=nonce)
        assert not verify_message(signed, "login", "app.near", b"short")
