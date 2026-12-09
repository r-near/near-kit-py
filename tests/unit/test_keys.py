import hashlib
import json

import base58
import pytest

from near.errors import InvalidAccountIdError, InvalidKeyError
from near.keys import (
    ML_DSA_65_HANDLE_DOMAIN,
    Ed25519KeyPair,
    KeyPairSigner,
    KeyType,
    MlDsa65KeyPair,
    PublicKey,
    _slip10_derive,
    _slip10_derive_node,
    generate_key,
    generate_seed_phrase,
    is_valid_account_id,
    key_from_seed_phrase,
    key_from_test_seed,
    load_credentials,
    ml_dsa_65_public_key_hash,
    parse_key,
    validate_account_id,
)


class TestTestSeedDerivation:
    def test_nearcore_committed_vector(self):
        # nearcore core/crypto/src/signature.rs test vector for seed "test".
        kp = key_from_test_seed("test")
        assert str(kp.public_key) == "ed25519:DcA2MzgpJbrUATQLLceocVckhhAqrkingax4oJ9kZ847"

    def test_sandbox_default_seed(self):
        # The nearprotocol/sandbox Docker image inits with --test-seed sandbox.
        kp = key_from_test_seed("sandbox")
        assert str(kp.public_key) == "ed25519:8m5xVk5HSrudbw9pptQPLnFsKYAmGGng5hzvjgARxso4"

    def test_too_long_seed_rejected(self):
        with pytest.raises(InvalidKeyError):
            key_from_test_seed("x" * 33)

    def test_empty_seed_rejected(self):
        with pytest.raises(InvalidKeyError):
            key_from_test_seed("")


class TestEd25519:
    def test_generate_and_round_trip(self):
        kp = generate_key()
        restored = Ed25519KeyPair.from_string(kp.secret_key)
        assert restored.public_key == kp.public_key

    def test_sign_verify(self):
        kp = generate_key()
        sig = kp.sign(b"hello")
        assert len(sig) == 64
        assert kp.public_key.verify(sig, b"hello")
        assert not kp.public_key.verify(sig, b"tampered")

    def test_from_seed_32_bytes(self):
        kp = Ed25519KeyPair(b"\x01" * 32)
        assert kp.public_key.key_type == KeyType.ED25519

    def test_mismatched_embedded_pubkey_rejected(self):
        kp = Ed25519KeyPair(b"\x01" * 32)
        bad = b"\x01" * 32 + b"\x00" * 32
        with pytest.raises(InvalidKeyError, match="does not match"):
            Ed25519KeyPair(bad)
        # Sanity: the real 64-byte form works.
        import base58 as b58

        raw = b58.b58decode(kp.secret_key.removeprefix("ed25519:"))
        assert Ed25519KeyPair(raw).public_key == kp.public_key

    def test_bad_length(self):
        with pytest.raises(InvalidKeyError):
            Ed25519KeyPair(b"\x01" * 31)

    def test_from_string_requires_prefix(self):
        with pytest.raises(InvalidKeyError, match="must start with"):
            Ed25519KeyPair.from_string("ml-dsa-65:whatever")

    def test_repr_shows_public_key_only(self):
        kp = generate_key()
        assert repr(kp) == f"Ed25519KeyPair(public_key={kp.public_key})"
        assert kp.secret_key not in repr(kp)


class TestPublicKey:
    def test_parse_round_trip(self):
        kp = generate_key()
        parsed = PublicKey.parse(str(kp.public_key))
        assert parsed == kp.public_key

    def test_unsupported_prefix(self):
        with pytest.raises(InvalidKeyError):
            PublicKey.parse("rsa:abc")

    def test_hash_handle_rejected(self):
        with pytest.raises(InvalidKeyError, match="view handle"):
            PublicKey.parse("ml-dsa-65-hash:" + "1" * 32)

    def test_wrong_length_rejected(self):
        with pytest.raises(InvalidKeyError, match="32 bytes"):
            PublicKey.parse("ed25519:2VfE")

    def test_invalid_base58_rejected(self):
        # "0" is not in the base58 alphabet.
        with pytest.raises(InvalidKeyError, match="Invalid base58"):
            PublicKey.parse("ed25519:0000")

    def test_repr_round_trips(self):
        pk = generate_key().public_key
        assert repr(pk) == f"PublicKey('{pk}')"

    def test_secp256k1_parses_but_cannot_verify(self):
        data = bytes(range(64))
        key_string = "secp256k1:" + base58.b58encode(data).decode()
        pk = PublicKey.parse(key_string)
        assert pk.key_type == KeyType.SECP256K1
        assert str(pk) == key_string
        assert pk.handle == key_string
        with pytest.raises(InvalidKeyError, match="not supported"):
            pk.verify(b"sig", b"msg")

    @pytest.mark.parametrize(
        ("key_type", "bad_length"),
        [
            (KeyType.ED25519, 31),
            (KeyType.ED25519, 33),
            (KeyType.SECP256K1, 32),
            (KeyType.ML_DSA_65, 32),
            (KeyType.ML_DSA_65, 1951),
        ],
    )
    def test_post_init_validates_length(self, key_type, bad_length):
        with pytest.raises(InvalidKeyError, match="bytes"):
            PublicKey(key_type, bytes(bad_length))

    def test_post_init_rejects_unknown_key_type(self):
        with pytest.raises(InvalidKeyError, match="Unsupported key type"):
            PublicKey(99, bytes(32))  # type: ignore[arg-type]

    @pytest.mark.parametrize("suffix", [" ", "\n", "\t"])
    def test_parse_rejects_whitespace(self, suffix):
        valid = str(generate_key().public_key)
        with pytest.raises(InvalidKeyError, match="Invalid base58"):
            PublicKey.parse(valid + suffix)
        prefix, payload = valid.split(":", 1)
        with pytest.raises(InvalidKeyError, match="Invalid base58"):
            PublicKey.parse(f"{prefix}:{suffix}{payload}")

    def test_parse_rejects_empty_payload(self):
        with pytest.raises(InvalidKeyError, match="Invalid base58"):
            PublicKey.parse("ed25519:")

    def test_handle_ed25519_matches_str(self):
        pk = generate_key().public_key
        assert pk.handle == str(pk)

    def test_handle_ml_dsa_65_golden_vectors(self):
        # Golden vectors from nearcore core/crypto/src/signature.rs & NEP-655.
        zero_pk = PublicKey(KeyType.ML_DSA_65, bytes(1952))
        assert zero_pk.handle == "ml-dsa-65-hash:GsDTSpXDhiutJazktZEpKNQZit7U91LskL2Fq541u8PJ"
        assert (
            ml_dsa_65_public_key_hash(bytes(1952))
            == hashlib.sha3_256(ML_DSA_65_HANDLE_DOMAIN + bytes(1952)).digest()
        )

        kp = MlDsa65KeyPair(bytes([3] * 32))
        assert kp.public_key.handle == "ml-dsa-65-hash:6n71rb79cVYLRLZP1EPw6XrU9zTXknEJgurpH54pNhba"

    def test_ml_dsa_65_public_key_hash_rejects_wrong_length(self):
        with pytest.raises(InvalidKeyError, match="1952 bytes"):
            ml_dsa_65_public_key_hash(bytes(32))


class TestMlDsa65:
    def test_generate_sign_verify(self):
        kp = MlDsa65KeyPair.generate()
        assert len(kp.public_key.data) == 1952
        sig = kp.sign(b"hello")
        assert len(sig) == 3309
        assert kp.public_key.verify(sig, b"hello")
        assert not kp.public_key.verify(sig, b"tampered")

    def test_seed_round_trip(self):
        kp = MlDsa65KeyPair(b"\x02" * 32)
        restored = MlDsa65KeyPair.from_string(kp.secret_key)
        assert restored.public_key == kp.public_key

    def test_expanded_secret_rejected(self):
        with pytest.raises(InvalidKeyError, match="seed form"):
            MlDsa65KeyPair(b"\x00" * 4032)

    def test_hash_handle_rejected(self):
        with pytest.raises(InvalidKeyError, match="view handle"):
            MlDsa65KeyPair.from_string("ml-dsa-65-hash:" + "1" * 32)

    def test_wrong_seed_length_rejected(self):
        with pytest.raises(InvalidKeyError, match="32 bytes"):
            MlDsa65KeyPair(b"\x00" * 31)

    def test_from_string_requires_prefix(self):
        with pytest.raises(InvalidKeyError, match="must start with"):
            MlDsa65KeyPair.from_string("ed25519:whatever")

    def test_repr_hides_key_material(self):
        kp = MlDsa65KeyPair(b"\x02" * 32)
        assert repr(kp) == "MlDsa65KeyPair(public_key=PublicKey('ml-dsa-65:...'))"

    def test_from_string_rejects_whitespace(self):
        kp = MlDsa65KeyPair(b"\x02" * 32)
        with pytest.raises(InvalidKeyError, match="Invalid base58"):
            MlDsa65KeyPair.from_string(kp.secret_key + " ")


class TestGenerateKey:
    def test_default_is_ed25519(self):
        kp = generate_key()
        assert isinstance(kp, Ed25519KeyPair)

    @pytest.mark.parametrize("key_type", ["ed25519", KeyType.ED25519])
    def test_ed25519_key_type(self, key_type):
        kp = generate_key(key_type)
        assert isinstance(kp, Ed25519KeyPair)

    @pytest.mark.parametrize("key_type", ["ml-dsa-65", KeyType.ML_DSA_65])
    def test_ml_dsa_65_key_type(self, key_type):
        kp = generate_key(key_type)
        assert isinstance(kp, MlDsa65KeyPair)
        sig = kp.sign(b"post-quantum")
        assert kp.public_key.verify(sig, b"post-quantum")

    @pytest.mark.parametrize("bad_type", ["secp256k1", KeyType.SECP256K1, "rsa", "", False, 0, 2])
    def test_invalid_key_type_rejected(self, bad_type):
        with pytest.raises(InvalidKeyError, match="Unsupported key type"):
            generate_key(bad_type)  # type: ignore[call-overload]


class TestParseKey:
    def test_dispatch(self):
        ed = generate_key()
        assert isinstance(parse_key(ed.secret_key), Ed25519KeyPair)
        ml = MlDsa65KeyPair.generate()
        assert isinstance(parse_key(ml.secret_key), MlDsa65KeyPair)

    def test_secp256k1_unsupported(self):
        with pytest.raises(InvalidKeyError, match="secp256k1"):
            parse_key("secp256k1:abc")

    def test_unknown_prefix_rejected(self):
        with pytest.raises(InvalidKeyError, match="Unsupported key type"):
            parse_key("rsa:abc")


class TestSeedPhrases:
    ABANDON_PHRASE = (
        "abandon abandon abandon abandon abandon abandon "
        "abandon abandon abandon abandon abandon about"
    )
    SLIP10_SEED_1 = "000102030405060708090a0b0c0d0e0f"
    SLIP10_SEED_2 = (
        "fffcf9f6f3f0edeae7e4e1dedbd8d5d2cfccc9c6c3c0bdbab7b4b1aeaba8a5a2"
        "9f9c999693908d8a8784817e7b7875726f6c696663605d5a5754514e4b484542"
    )

    def test_generate_lengths(self):
        assert len(generate_seed_phrase().split()) == 12
        for count in (12, 15, 18, 21, 24):
            assert len(generate_seed_phrase(count).split()) == count
        assert len(generate_seed_phrase(key_type=KeyType.ED25519).split()) == 12

    @pytest.mark.parametrize("key_type", ["ml-dsa-65", KeyType.ML_DSA_65])
    def test_generate_ml_dsa_65_defaults_to_24_and_allows_18_21_24(self, key_type):
        assert len(generate_seed_phrase(key_type=key_type).split()) == 24
        for count in (18, 21, 24):
            assert len(generate_seed_phrase(count, key_type=key_type).split()) == count

    @pytest.mark.parametrize("count", [12, 15, 13, 0, -1])
    @pytest.mark.parametrize("key_type", ["ml-dsa-65", KeyType.ML_DSA_65])
    def test_generate_ml_dsa_65_rejects_short_word_counts(self, count, key_type):
        with pytest.raises(InvalidKeyError, match="NEP-649"):
            generate_seed_phrase(count, key_type=key_type)

    @pytest.mark.parametrize("flag", [True, False])
    def test_generate_rejects_bool_word_count(self, flag):
        with pytest.raises(InvalidKeyError, match="bool"):
            generate_seed_phrase(flag)
        with pytest.raises(InvalidKeyError, match="bool"):
            generate_seed_phrase(flag, key_type="ml-dsa-65")

    @pytest.mark.parametrize("bad_type", ["secp256k1", KeyType.SECP256K1, "rsa", False, 0])
    def test_generate_rejects_invalid_key_type(self, bad_type):
        with pytest.raises(InvalidKeyError, match="Unsupported key type"):
            generate_seed_phrase(key_type=bad_type)  # type: ignore[arg-type]

    def test_deterministic(self):
        phrase = generate_seed_phrase()
        a = key_from_seed_phrase(phrase)
        b = key_from_seed_phrase(phrase)
        assert a.public_key == b.public_key

    def test_normalization(self):
        phrase = generate_seed_phrase()
        messy = "  " + phrase.upper().replace(" ", "   ") + " "
        assert key_from_seed_phrase(messy).public_key == key_from_seed_phrase(phrase).public_key

    def test_bip39_golden_vector_ed25519(self):
        expected = "ed25519:6j4b6zUaty6fD1awqcGCCU9JYGCWYUgdJhQrzfZhqE25"
        assert str(key_from_seed_phrase(self.ABANDON_PHRASE).public_key) == expected
        assert (
            str(key_from_seed_phrase(self.ABANDON_PHRASE, key_type=KeyType.ED25519).public_key)
            == expected
        )

    @pytest.mark.parametrize("key_type", ["ml-dsa-65", KeyType.ML_DSA_65])
    def test_bip39_golden_vector_ml_dsa_65(self, key_type):
        # Recovery accepts 12-word BIP-39 phrases even though NEP-649 restricts generation.
        expected = "ml-dsa-65:7t9yn5gKtyA9EwqwGCHe6WeDdDhDQkRDVhASM7ZvRoum"
        kp = key_from_seed_phrase(self.ABANDON_PHRASE, key_type=key_type)
        assert isinstance(kp, MlDsa65KeyPair)
        assert kp.secret_key == expected
        sig = kp.sign(b"nep-649")
        assert kp.public_key.verify(sig, b"nep-649")

    @pytest.mark.parametrize(
        ("seed_hex", "path", "expected_chain_hex", "expected_pk_sha256"),
        [
            # SLIP-0010 Seed 1 (satoshilabs/slips#1968 / NEP-649)
            (
                SLIP10_SEED_1,
                "m",
                "7e74b6275f92cc4fb2cbdac0c63cb5e7ac2bce1ded2b7dbc7bf2232f772578d5",
                "f41b8366cd9b720dbab9dfcefde673e4c19798192d7543f30f277e57e77ba457",
            ),
            (
                SLIP10_SEED_1,
                "m/0'",
                "d8b27c87ec212d6501629199262a9d0d66ec26deab313c26a474bc4ddd5dce7c",
                "1d9d7fce0a1560acef9b117f3e3022cb0bdd46f30a3134db33165baf66b53e7e",
            ),
            (
                SLIP10_SEED_1,
                "m/0'/1'/2'/2'/1000000000'",
                "dc65d6cf4fa993c2f04fae2b41d70d8c5ba4c9d2042ea5720bf42a2315a6b7db",
                "9591ff122a7eff9cd64100f2123e678db9c257815ec5570b0b6acd8847e62f24",
            ),
            # SLIP-0010 Seed 2 (satoshilabs/slips#1968 / NEP-649)
            (
                SLIP10_SEED_2,
                "m",
                "0e696f43f0e71c1c9febf61f43f10903385b78cee5871915472027b25ba755cc",
                "36233a01384e7081becf4da903d10fe7d357da9061cbed1983819fe0a0ced509",
            ),
            (
                SLIP10_SEED_2,
                "m/0'/2147483647'/1'/2147483646'/2'",
                "55a202d3f7803dd79e31c454e65eb7da49dee824b467bfed5204df980e71571d",
                "4b6c9f1dd1a811fe704c1355e32c43b63007317868ed6c3fce385f11c1b5da39",
            ),
        ],
    )
    def test_slip10_ml_dsa_65_golden_vectors(
        self, seed_hex, path, expected_chain_hex, expected_pk_sha256
    ):
        seed = bytes.fromhex(seed_hex)
        derived_seed, chain_code = _slip10_derive_node(path, seed, salt=b"ML-DSA-65 seed")
        assert chain_code.hex() == expected_chain_hex
        assert _slip10_derive(path, seed, salt=b"ML-DSA-65 seed") == derived_seed
        kp = MlDsa65KeyPair(derived_seed)
        assert hashlib.sha256(kp.public_key.data).hexdigest() == expected_pk_sha256

    def test_slip10_accepts_h_notation_and_bare_master(self):
        kp_apostrophe = key_from_seed_phrase(self.ABANDON_PHRASE, path="m/44'/397'/0'")
        kp_h = key_from_seed_phrase(self.ABANDON_PHRASE, path="m/44H/397H/0H")
        assert kp_h.public_key == kp_apostrophe.public_key

        master = key_from_seed_phrase(self.ABANDON_PHRASE, path="m")
        assert master.public_key != kp_apostrophe.public_key

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "m/",
            "m/0",
            "m/44'/397'/0",
            "m/44'/397'/0'\n",
            "m/44'/397'/\u0661'",
            "m/44'/397'/2147483648'",
            "m/44'/397'/999999999999'",
            "m/0h",
        ],
    )
    def test_slip10_invalid_paths_rejected(self, bad_path):
        with pytest.raises(InvalidKeyError):
            _slip10_derive(bad_path, b"\x00" * 16)

    def test_invalid_phrase(self):
        with pytest.raises(InvalidKeyError):
            key_from_seed_phrase("not a valid phrase at all")

    def test_key_from_seed_phrase_invalid_key_type(self):
        with pytest.raises(InvalidKeyError, match="Unsupported key type"):
            key_from_seed_phrase(self.ABANDON_PHRASE, key_type="secp256k1")  # type: ignore[call-overload]

    def test_invalid_word_count(self):
        with pytest.raises(InvalidKeyError, match="word_count"):
            generate_seed_phrase(13)

    def test_non_hardened_path_rejected(self):
        with pytest.raises(InvalidKeyError, match="Invalid derivation path"):
            key_from_seed_phrase(generate_seed_phrase(), path="m/44'/397'/0")

    def test_derived_key_signs(self):
        kp = key_from_seed_phrase(generate_seed_phrase())
        assert kp.public_key.verify(kp.sign(b"x"), b"x")


class TestCredentials:
    def test_load(self, tmp_path):
        kp = generate_key()
        creds_dir = tmp_path / "testnet"
        creds_dir.mkdir()
        (creds_dir / "alice.testnet.json").write_text(
            json.dumps(
                {
                    "account_id": "alice.testnet",
                    "public_key": str(kp.public_key),
                    "private_key": kp.secret_key,
                }
            )
        )
        signer = load_credentials("alice.testnet", "testnet", credentials_dir=tmp_path)
        assert isinstance(signer, KeyPairSigner)
        assert signer.account_id == "alice.testnet"
        assert signer.public_key == kp.public_key

    def test_secret_key_field_accepted(self, tmp_path):
        kp = generate_key()
        creds_dir = tmp_path / "testnet"
        creds_dir.mkdir()
        (creds_dir / "bob.testnet.json").write_text(
            json.dumps({"account_id": "bob.testnet", "secret_key": kp.secret_key})
        )
        assert load_credentials("bob.testnet", "testnet", credentials_dir=tmp_path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(InvalidKeyError, match="No credentials file"):
            load_credentials("ghost.testnet", "testnet", credentials_dir=tmp_path)

    def test_file_without_key_rejected(self, tmp_path):
        creds_dir = tmp_path / "testnet"
        creds_dir.mkdir()
        (creds_dir / "keyless.testnet.json").write_text(
            json.dumps({"account_id": "keyless.testnet"})
        )
        with pytest.raises(InvalidKeyError, match="no private_key"):
            load_credentials("keyless.testnet", "testnet", credentials_dir=tmp_path)


class TestAccountIds:
    @pytest.mark.parametrize(
        "account_id",
        ["alice.near", "sandbox", "a-b_c.d-e", "sub.alice.testnet", "ab", "0x123.near"],
    )
    def test_valid(self, account_id):
        assert is_valid_account_id(account_id)
        assert validate_account_id(account_id) == account_id

    @pytest.mark.parametrize(
        "account_id",
        [
            "a",
            "Alice.near",
            "a..b",
            "-ab",
            "ab-",
            "a b",
            "x" * 65,
            "",
            "alice.near\n",
            "ab\n",
            "\u0661\u0662.near",
            "\uff10\uff11.near",
            "\ufeffalice.near",
        ],
    )
    def test_invalid(self, account_id):
        assert not is_valid_account_id(account_id)
        with pytest.raises(InvalidAccountIdError):
            validate_account_id(account_id)
