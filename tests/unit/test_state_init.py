"""NEP-616 deterministic (0s) and NEP-655 universal (0u) account IDs & codecs."""

import hashlib

import base58
import pytest

from near import (
    InvalidKeyError,
    KeyType,
    MlDsa65KeyPair,
    PublicKey,
    UniversalStateInit,
    derive_deterministic_account_id,
    derive_universal_account_id,
    deterministic_state_init,
    generate_key,
    is_deterministic_account_id,
    is_universal_account_id,
)
from near.state_init import _crockford_b32, _keccak256
from near.wire import (
    DeterministicAccountStateInit,
    GlobalContractIdentifier,
    PublicKeyHandleWire,
    format_public_key_handle,
    to_wire_public_key_handle,
)


def _u32(n: int) -> bytes:
    return n.to_bytes(4, "little")


def _bytes(b: bytes) -> bytes:
    return _u32(len(b)) + b


# Golden vectors generated with near-kit-ts (utils/state-init.ts deriveAccountId,
# @noble/hashes keccak_256, @zorsh/zorsh 0.5.0) for the cases whose encoding does
# not involve map ordering. See the class docstring below for the map case.
TS_DERIVED_BY_HASH = "0sd7edcaae250c1c526ddd82f35d6034996c0c1060"  # code hash = bytes(range(32))
TS_DERIVED_EMPTY_BY_ACCOUNT = (
    "0s2293da2d32cd0a067950616036ff973884abab0a"  # publisher.near, no data
)


class TestKeccak256:
    """The hash must be the original Keccak (``0x01`` padding), which is what
    NEP-616 and Ethereum use — not FIPS-202 SHA3-256, which pads with ``0x06``.
    """

    @pytest.mark.parametrize(
        ("data", "digest"),
        [
            (b"", "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"),
            (b"hello world", "47173285a8d7341e5e972fc677286384f802f8ef42a5ec5f03bbfa254cb01fad"),
        ],
    )
    def test_known_vectors(self, data, digest):
        assert _keccak256(data).hex() == digest

    def test_is_not_sha3_256(self):
        assert _keccak256(b"") != hashlib.sha3_256(b"").digest()


class TestDerivation:
    def test_matches_near_kit_ts_by_code_hash(self):
        state_init = DeterministicAccountStateInit(
            code=GlobalContractIdentifier.CodeHash(code_hash=bytes(range(32)))
        )
        assert derive_deterministic_account_id(state_init) == TS_DERIVED_BY_HASH

    def test_matches_near_kit_ts_by_account_without_data(self):
        state_init = DeterministicAccountStateInit(
            code=GlobalContractIdentifier.AccountId(account_id="publisher.near")
        )
        assert derive_deterministic_account_id(state_init) == TS_DERIVED_EMPTY_BY_ACCOUNT

    def test_shape(self):
        action = deterministic_state_init(account_id="publisher.near", deposit="1 NEAR")
        derived = derive_deterministic_account_id(action.state_init)
        assert len(derived) == 42
        assert is_deterministic_account_id(derived)

    def test_data_changes_the_id(self):
        without = deterministic_state_init(account_id="publisher.near", deposit="1 NEAR")
        with_data = deterministic_state_init(
            account_id="publisher.near", data={b"k": b"v"}, deposit="1 NEAR"
        )
        assert derive_deterministic_account_id(without.state_init) != (
            derive_deterministic_account_id(with_data.state_init)
        )


class TestCanonicalMap:
    """``data`` is a BTreeMap on the wire: keys sorted bytewise, no duplicates.

    Insertion order must not leak into the bytes, or two clients would derive
    two different IDs for the same state — the sandbox re-derives the ID from
    its own canonical encoding and rejects a mismatch, which the integration
    suite exercises with the same out-of-order keys used here.
    """

    def test_entries_sorted_bytewise_regardless_of_insertion_order(self):
        a = deterministic_state_init(
            account_id="p.near", data={b"zeta": b"last", b"alpha": b"first"}, deposit="1 NEAR"
        )
        b = deterministic_state_init(
            account_id="p.near", data={b"alpha": b"first", b"zeta": b"last"}, deposit="1 NEAR"
        )
        assert a.state_init.data == [(b"alpha", b"first"), (b"zeta", b"last")]
        assert a.state_init.to_borsh() == b.state_init.to_borsh()
        assert derive_deterministic_account_id(a.state_init) == derive_deterministic_account_id(
            b.state_init
        )

    def test_exact_bytes(self):
        action = deterministic_state_init(
            account_id="p.near", data={b"\x10": b"b", b"\x02": b"a"}, deposit="1 NEAR"
        )
        expected = (
            b"\x00\x01"  # DeterministicAccountStateInit::V1 tag, AccountId variant
            + _bytes(b"p.near")
            + _u32(2)  # map length
            + _bytes(b"\x02")
            + _bytes(b"a")
            + _bytes(b"\x10")
            + _bytes(b"b")
        )
        assert action.state_init.to_borsh() == expected

    def test_bytewise_not_lexicographic_by_length(self):
        # b"ab" < b"b" bytewise (0x61 < 0x62) even though it is longer.
        action = deterministic_state_init(
            account_id="p.near", data={b"b": b"", b"ab": b""}, deposit="1 NEAR"
        )
        assert [k for k, _ in action.state_init.data] == [b"ab", b"b"]

    def test_duplicate_keys_rejected(self):
        with pytest.raises(ValueError, match="duplicate state-init key"):
            DeterministicAccountStateInit(
                code=GlobalContractIdentifier.AccountId(account_id="p.near"),
                data=[(b"k", b"1"), (b"k", b"2")],
            )

    def test_non_bytes_keys_or_values_rejected(self):
        with pytest.raises(TypeError, match="bytes-like"):
            DeterministicAccountStateInit(
                code=GlobalContractIdentifier.AccountId(account_id="p.near"),
                data={3: b"val"},  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="bytes-like"):
            DeterministicAccountStateInit(
                code=GlobalContractIdentifier.AccountId(account_id="p.near"),
                data={b"key": 4},  # type: ignore[arg-type]
            )

    def test_round_trip_keeps_pairs(self):
        state_init = DeterministicAccountStateInit(
            code=GlobalContractIdentifier.CodeHash(code_hash=bytes(32)),
            data={b"k": b"v"},
        )
        assert DeterministicAccountStateInit.from_borsh(state_init.to_borsh()) == state_init

    def test_unknown_version_rejected_on_decode(self):
        state_init = DeterministicAccountStateInit(
            code=GlobalContractIdentifier.AccountId(account_id="p.near")
        )
        with pytest.raises(Exception, match="version"):
            DeterministicAccountStateInit.from_borsh(b"\x01" + state_init.to_borsh()[1:])

    def test_non_canonical_unsorted_bytes_rejected_on_decode(self):
        unsorted = (
            b"\x00\x01"
            + _bytes(b"p.near")
            + _u32(2)
            + _bytes(b"b")
            + _bytes(b"2")
            + _bytes(b"a")
            + _bytes(b"1")
        )
        with pytest.raises(ValueError, match="Non-canonical"):
            DeterministicAccountStateInit.from_borsh(unsorted)


class TestIsDeterministicAccountId:
    @pytest.mark.parametrize(
        "account_id",
        [
            "0s" + "0" * 40,
            "0s2293da2d32cd0a067950616036ff973884abab0a",
        ],
    )
    def test_accepts(self, account_id):
        assert is_deterministic_account_id(account_id)

    @pytest.mark.parametrize(
        "account_id",
        [
            "alice.near",
            "0x2293da2d32cd0a067950616036ff973884abab0a",  # Ethereum-style implicit
            "0s2293da2d32cd0a067950616036ff973884abab0",  # 39 hex chars
            "0s2293da2d32cd0a067950616036ff973884abab0a0",  # 41 hex chars
            "0S2293DA2D32CD0A067950616036FF973884ABAB0A",  # uppercase
            "0s2293da2d32cd0a067950616036ff973884abab0g",  # non-hex
            "0s" + "0" * 40 + "\n",  # trailing newline
            "",
        ],
    )
    def test_rejects(self, account_id):
        assert not is_deterministic_account_id(account_id)


# ---------------------------------------------------------------------------
# NEP-655 Universal Accounts (0u) + PublicKeyHandle + Canonical Decoding
# ---------------------------------------------------------------------------


class TestCrockfordBase32:
    """Known-answer vectors from nearcore ``universal_account_id.rs:81-104``."""

    @pytest.mark.parametrize(
        ("digest", "expected"),
        [
            (bytes([0x00] * 32), "0u" + "0" * 52),
            (bytes([0xFF] * 32), "0u" + "z" * 51 + "g"),
            (bytes(range(32)), "0u000g40r40m30e209185gr38e1w8124gk2gahc5rr34d1p70x3rfg"),
            (
                bytes((7 * i) & 0xFF for i in range(32)),
                "0u003gw58w4cn32e1z8s6n8pv2d5r7ezm5hj9sn8d8nyvbvh6btbcg",
            ),
        ],
    )
    def test_kats(self, digest, expected):
        assert "0u" + _crockford_b32(digest) == expected
        assert is_universal_account_id(expected)

    def test_wrong_length_rejected(self):
        with pytest.raises(ValueError, match="32-byte"):
            _crockford_b32(b"short")


class TestPublicKeyHandles:
    def test_ml_dsa_65_golden_handles(self):
        zero_pk = PublicKey(KeyType.ML_DSA_65, bytes(1952))
        assert zero_pk.handle == "ml-dsa-65-hash:GsDTSpXDhiutJazktZEpKNQZit7U91LskL2Fq541u8PJ"
        assert (
            format_public_key_handle(to_wire_public_key_handle(str(zero_pk)))
            == "ml-dsa-65-hash:GsDTSpXDhiutJazktZEpKNQZit7U91LskL2Fq541u8PJ"
        )
        seeded = MlDsa65KeyPair(bytes([3] * 32))
        assert (
            seeded.public_key.handle
            == "ml-dsa-65-hash:6n71rb79cVYLRLZP1EPw6XrU9zTXknEJgurpH54pNhba"
        )
        assert (
            format_public_key_handle(to_wire_public_key_handle(seeded))
            == "ml-dsa-65-hash:6n71rb79cVYLRLZP1EPw6XrU9zTXknEJgurpH54pNhba"
        )

    def test_ed25519_secp256k1_and_handle_passthrough(self):
        ed = generate_key()
        assert ed.public_key.handle == str(ed.public_key)
        assert format_public_key_handle(to_wire_public_key_handle(ed)) == str(ed.public_key)
        assert format_public_key_handle(to_wire_public_key_handle(str(ed.public_key))) == str(
            ed.public_key
        )
        secp = "secp256k1:" + base58.b58encode(bytes(range(64))).decode()
        assert format_public_key_handle(to_wire_public_key_handle(secp)) == secp
        h = PublicKeyHandleWire.MlDsa65Hash(data=bytes([0x11] * 32))
        assert to_wire_public_key_handle(h) == h
        formatted = format_public_key_handle(h)
        assert format_public_key_handle(to_wire_public_key_handle(formatted)) == formatted

    @pytest.mark.parametrize(
        "bad",
        [
            "ed25519: " + base58.b58encode(bytes(32)).decode(),
            "ed25519:" + base58.b58encode(bytes(32)).decode() + " ",
            "ml-dsa-65-hash:" + base58.b58encode(bytes(32)).decode() + "\n",
            "ml-dsa-65-hash:2VfE",  # wrong length
            "ed25519:2VfE",
            "secp256k1:2VfE",
            "ml-dsa-65:2VfE",
            "rsa:abc",
        ],
    )
    def test_rejects_malformed_and_whitespace_handles(self, bad):
        with pytest.raises(InvalidKeyError):
            to_wire_public_key_handle(bad)

    def test_rejects_wrong_handle_and_state_init_types(self):
        with pytest.raises(TypeError, match="Expected public key"):
            to_wire_public_key_handle(123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="access_keys"):
            UniversalStateInit(access_keys="ed25519:abc")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="bytes-like"):
            UniversalStateInit.from_borsh("not-bytes")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="target must be"):
            derive_universal_account_id(123)  # type: ignore[arg-type]


class TestUniversalAccountDerivation:
    def test_nearcore_key_only_vector(self):
        handle = PublicKeyHandleWire.MlDsa65Hash(data=bytes([0x11] * 32))
        state = UniversalStateInit(access_keys=[handle])
        expected_raw = bytes.fromhex("0000000000000100000003" + "11" * 32)
        expected_id = "0ux8te7g99f9kqzdtp9h4qnwt9aczpgayymmtbdc50w199rcw3at1g"
        assert state.to_borsh() == expected_raw
        assert derive_universal_account_id(state) == expected_id
        assert derive_universal_account_id(expected_raw) == expected_id
        assert derive_universal_account_id(format_public_key_handle(handle)) == expected_id

    def test_nearcore_contract_vector(self):
        state = UniversalStateInit(
            code=GlobalContractIdentifier.CodeHash(code_hash=bytes([0x22] * 32)),
            data={b"key": b"value"},
        )
        assert (
            derive_universal_account_id(state)
            == "0uzvdgbyea2rd8ywx0kw3cg4vc0ez1x5fc2gyks4fdz9ae0xxvzan0"
        )

    def test_nearcore_mainnet_wallet_0s_and_0u_vector(self):
        code = GlobalContractIdentifier.AccountId(
            account_id="0sb0d7ef4f935c6ef78e08ad03569767aaec4223a3"
        )
        data = {
            b"": bytes.fromhex(
                "01000000008565df94b8caab08f28cdd2ee014b800915741d4694fa840e50cca02"
                "ae5c6466100e00000000000000000000000000000000000000000000"
            )
        }
        det = DeterministicAccountStateInit(code=code, data=data)
        uni = UniversalStateInit(code=code, data=data)
        assert derive_deterministic_account_id(det) == "0scdb6cfeed476fc878af9d3246768cbe803714c87"
        assert (
            derive_universal_account_id(uni)
            == "0u4bfkw2qvgfzbf7zzkxykcppqymn0p2hbayjee3ygzrbhmmtyejx0"
        )

    def test_key_only_shorthand_consistency(self):
        for kp in (generate_key(), MlDsa65KeyPair(bytes([3] * 32))):
            by_kp = derive_universal_account_id(kp)
            by_pk = derive_universal_account_id(kp.public_key)
            by_str = derive_universal_account_id(str(kp.public_key))
            by_handle = derive_universal_account_id(kp.public_key.handle)
            by_model = derive_universal_account_id(UniversalStateInit(access_keys=[kp]))
            assert by_kp == by_pk == by_str == by_handle == by_model
            assert is_universal_account_id(by_kp)

    def test_access_keys_sorted_by_tag_and_deduplicated(self):
        h_ml = PublicKeyHandleWire.MlDsa65Hash(data=bytes([0x00] * 32))
        h_secp = PublicKeyHandleWire.Secp256k1(data=bytes([0x00] * 64))
        h_ed_hi = PublicKeyHandleWire.Ed25519(data=bytes([0xFF] * 32))
        h_ed_lo = PublicKeyHandleWire.Ed25519(data=bytes([0x00] * 32))
        state = UniversalStateInit(access_keys=[h_ml, h_ed_hi, h_secp, h_ed_lo, h_ml, h_ed_lo])
        assert state.access_keys == [h_ed_lo, h_ed_hi, h_secp, h_ml]

    @pytest.mark.parametrize("bad_id", ["Alice.near", "code.near\n", "\ufeffcode.near", "١٢.near"])
    def test_invalid_code_account_id_rejected(self, bad_id):
        with pytest.raises(ValueError, match="invalid global contract account_id"):
            UniversalStateInit(code=GlobalContractIdentifier.AccountId(account_id=bad_id))


class TestUniversalStateInitCanonicalVectors:
    """near-global-contracts 0.3.6 / NEP-655 canonicality test vectors."""

    @pytest.mark.parametrize(
        ("name", "raw_hex", "expected_id"),
        [
            (
                "empty",
                "00000000000000000000",
                "0u1kajgpx8a97y8ap8y03pvt8kbm2p2cn9k5h17bgw1wa21j88865g",
            ),
            (
                "code by account id",
                "00010109000000636f64652e6e6561720000000000000000",
                "0uartat3agnh029e3nqsqzxtz5pd3130stv6a2eafszq4vgg56kaag",
            ),
            (
                "code by hash",
                "000100" + "22" * 32 + "0000000000000000",
                "0uk6fe1b5tnfxn87yhtc36czcehzd4ngf25crhj17871kax56nhxx0",
            ),
            (
                "lexicographic storage keys and opaque values",
                (
                    "0000040000000000000002000000ff0002000000616117000000"
                    "6e6f742061206e657374656420737461746520696e6974010000006200000000"
                    "01000000ff010000000000000000"
                ),
                "0uf40jrgvp9rttcztes53rc41yrsagjqy8e10ep87vat8k577c5kn0",
            ),
            (
                "all handle tags and bytes",
                "00000000000004000000"
                "00" + "00" * 32 + "00" + "ff" * 32 + "01" + "00" * 64 + "03" + "00" * 32,
                "0uje8f9e2zg9xn68xbrema9bn86d8e3b670rk9znyqk1km8gxwpczg",
            ),
            (
                "key-only known answer",
                "0000000000000100000003" + "11" * 32,
                "0ux8te7g99f9kqzdtp9h4qnwt9aczpgayymmtbdc50w199rcw3at1g",
            ),
        ],
    )
    def test_valid_vectors(self, name, raw_hex, expected_id):
        raw = bytes.fromhex(raw_hex)
        decoded = UniversalStateInit.from_borsh(raw)
        assert decoded.to_borsh().hex() == raw_hex
        assert derive_universal_account_id(raw) == expected_id
        assert derive_universal_account_id(decoded) == expected_id
        assert is_universal_account_id(expected_id)

    @pytest.mark.parametrize(
        ("name", "raw_hex"),
        [
            ("unsorted storage keys", "0000020000000100000062000000000200000061610000000000000000"),
            (
                "duplicate storage key equal values",
                "000002000000010000006101000000310100000061010000003100000000",
            ),
            (
                "duplicate storage key different values",
                "000002000000010000006101000000310100000061010000003200000000",
            ),
            (
                "unsorted same-tag handles",
                "0000000000000200000000" + "ff" * 32 + "00" + "00" * 32,
            ),
            (
                "unsorted mixed-tag handles",
                "0000000000000200000003" + "00" * 32 + "01" + "00" * 64,
            ),
            (
                "duplicate handles",
                "0000000000000200000000" + "00" * 32 + "00" + "00" * 32,
            ),
        ],
    )
    def test_non_canonical_rejected(self, name, raw_hex):
        raw = bytes.fromhex(raw_hex)
        with pytest.raises(ValueError, match="Non-canonical"):
            UniversalStateInit.from_borsh(raw)

    @pytest.mark.parametrize(
        ("name", "raw_hex"),
        [
            ("empty input", ""),
            ("truncated state", "00"),
            ("unknown version", "01000000000000000000"),
            ("trailing bytes", "0000000000000000000000"),
            ("invalid option tag", "00020000000000000000"),
            ("invalid code tag", "0001020000000000000000"),
            ("invalid account id", "00010101000000210000000000000000"),
            (
                "UTF-8 BOM-prefixed code account id",
                "0001010c000000efbbbf636f64652e6e6561720000000000000000",
            ),
            ("truncated account id", "00010109000000636f6465"),
            ("invalid full ML-DSA key tag 0x02", "0000000000000100000002" + "00" * 32),
            ("truncated handle", "0000000000000100000003" + "00" * 31),
            ("truncated data length", "0000010000"),
            ("oversized declared data count", "0000ffffffff"),
            ("oversized declared key length", "000001000000ffffffff"),
        ],
    )
    def test_malformed_rejected(self, name, raw_hex):
        raw = bytes.fromhex(raw_hex)
        with pytest.raises(ValueError, match="Malformed"):
            UniversalStateInit.from_borsh(raw)


class TestIsUniversalAccountId:
    @pytest.mark.parametrize(
        "account_id",
        [
            "0u" + "0" * 52,
            "0u" + "z" * 51 + "g",
            "0ux8te7g99f9kqzdtp9h4qnwt9aczpgayymmtbdc50w199rcw3at1g",
        ],
    )
    def test_accepts(self, account_id):
        assert is_universal_account_id(account_id)

    @pytest.mark.parametrize(
        "account_id",
        [
            "alice.near",
            "0s" + "0" * 40,
            "0u" + "0" * 51 + "1",  # final symbol must be 0 or g
            "0u" + "0" * 51 + "z",
            "0u" + "i" + "0" * 51,  # excluded Crockford char i
            "0u" + "l" + "0" * 51,  # excluded Crockford char l
            "0u" + "o" + "0" * 51,  # excluded Crockford char o
            "0u" + "u" + "0" * 51,  # excluded Crockford char u
            "0u" + "0" * 51,  # too short
            "0u" + "0" * 53,  # too long
            "0U" + "0" * 52,  # uppercase
            "0u" + "0" * 52 + "\n",  # trailing newline
            "",
        ],
    )
    def test_rejects(self, account_id):
        assert not is_universal_account_id(account_id)
