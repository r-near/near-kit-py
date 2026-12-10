# CHANGELOG

<!-- version list -->

## v1.4.0 (2026-12-10)

### Chores

- **cov**: Exclude typing @overload stubs and cover sync send_external_call NONE
  ([#7](https://github.com/r-near/near-kit-py/pull/7),
  [`fecdae4`](https://github.com/r-near/near-kit-py/commit/fecdae49f6996c8390bec96c5459d04321e566f9))

### Features

- Add nearcore 2.15 protocol support (NEP-655, NEP-667) and RPC/client hardening
  ([#7](https://github.com/r-near/near-kit-py/pull/7),
  [`fecdae4`](https://github.com/r-near/near-kit-py/commit/fecdae49f6996c8390bec96c5459d04321e566f9))

- Add nearcore 2.15 protocol support and post-quantum parity
  ([#7](https://github.com/r-near/near-kit-py/pull/7),
  [`fecdae4`](https://github.com/r-near/near-kit-py/commit/fecdae49f6996c8390bec96c5459d04321e566f9))

- **keys,nep413**: Add NEP-649 PQ derivation, PublicKey.handle, and ML-DSA-65 NEP-413
  ([#7](https://github.com/r-near/near-kit-py/pull/7),
  [`fecdae4`](https://github.com/r-near/near-kit-py/commit/fecdae49f6996c8390bec96c5459d04321e566f9))

### Refactoring

- Fix post-autopsy bugs and trim wire/client boilerplate
  ([#7](https://github.com/r-near/near-kit-py/pull/7),
  [`fecdae4`](https://github.com/r-near/near-kit-py/commit/fecdae49f6996c8390bec96c5459d04321e566f9))

### Testing

- Close remaining branch coverage gaps in 2.15 code paths
  ([#7](https://github.com/r-near/near-kit-py/pull/7),
  [`fecdae4`](https://github.com/r-near/near-kit-py/commit/fecdae49f6996c8390bec96c5459d04321e566f9))

- **integration**: End-to-end nearcore 2.15.1 coverage for 0u accounts, PQ keys and external calls
  ([#7](https://github.com/r-near/near-kit-py/pull/7),
  [`fecdae4`](https://github.com/r-near/near-kit-py/commit/fecdae49f6996c8390bec96c5459d04321e566f9))


## v1.3.0 (2026-09-14)

### Bug Fixes

- **client**: Serialize strict-nonce sends per key
  ([#5](https://github.com/r-near/near-kit-py/pull/5),
  [`30d72cf`](https://github.com/r-near/near-kit-py/commit/30d72cfae71ae82373fa0ede683cce23323e1a7d))

### Features

- **actions**: Drop DelegateV2, use pycryptodome keccak, address review
  ([#5](https://github.com/r-near/near-kit-py/pull/5),
  [`30d72cf`](https://github.com/r-near/near-kit-py/commit/30d72cfae71ae82373fa0ede683cce23323e1a7d))

- **actions**: Full nearcore 2.13 action parity ([#5](https://github.com/r-near/near-kit-py/pull/5),
  [`30d72cf`](https://github.com/r-near/near-kit-py/commit/30d72cfae71ae82373fa0ede683cce23323e1a7d))

### Testing

- Cover plugin waits, polling timeouts, token edges, async client parity
  ([#4](https://github.com/r-near/near-kit-py/pull/4),
  [`7b22bf0`](https://github.com/r-near/near-kit-py/commit/7b22bf09c2926e0094d37654f2645463267dff5c))

- Restore coverage measurement broken by pytest plugin autoload
  ([#4](https://github.com/r-near/near-kit-py/pull/4),
  [`7b22bf0`](https://github.com/r-near/near-kit-py/commit/7b22bf09c2926e0094d37654f2645463267dff5c))


## v1.2.0 (2026-07-21)

### Bug Fixes

- Harden TokenAmount value semantics per review ([#2](https://github.com/r-near/near-kit-py/pull/2),
  [`79adc9a`](https://github.com/r-near/near-kit-py/commit/79adc9a4d367501077abafedc6d2b752b844bb46))

### Features

- **tokens**: NEP-141 FT and NEP-171 NFT helpers
  ([#2](https://github.com/r-near/near-kit-py/pull/2),
  [`79adc9a`](https://github.com/r-near/near-kit-py/commit/79adc9a4d367501077abafedc6d2b752b844bb46))

### Testing

- **sandbox**: Honor NEAR_SANDBOX_URL for the integration sandbox
  ([#2](https://github.com/r-near/near-kit-py/pull/2),
  [`79adc9a`](https://github.com/r-near/near-kit-py/commit/79adc9a4d367501077abafedc6d2b752b844bb46))


## v1.1.0 (2026-07-21)

### Bug Fixes

- Address review findings in sandbox pytest plugin
  ([#3](https://github.com/r-near/near-kit-py/pull/3),
  [`13ea327`](https://github.com/r-near/near-kit-py/commit/13ea327fc1971b7623c2df29e4d17fd0b9567b67))

### Documentation

- **readme**: Add CI, codecov, PyPI, python, and license badges
  ([`6124036`](https://github.com/r-near/near-kit-py/commit/61240364416fc3c6487f38e9e2a9c96e6f9e0a8e))

### Features

- **testing**: Pytest plugin with auto-managed sandbox fixtures
  ([#3](https://github.com/r-near/near-kit-py/pull/3),
  [`13ea327`](https://github.com/r-near/near-kit-py/commit/13ea327fc1971b7623c2df29e4d17fd0b9567b67))

### Testing

- Allow NEAR_SANDBOX_URL override for integration suite
  ([#1](https://github.com/r-near/near-kit-py/pull/1),
  [`13e10fd`](https://github.com/r-near/near-kit-py/commit/13e10fd26d2bf34159fda3dcf3deb3aca5445ddb))

- Honor NEAR_SANDBOX_URL in module one-shot tests
  ([#1](https://github.com/r-near/near-kit-py/pull/1),
  [`13e10fd`](https://github.com/r-near/near-kit-py/commit/13e10fd26d2bf34159fda3dcf3deb3aca5445ddb))

- Raise coverage from 80% to 99% ([#1](https://github.com/r-near/near-kit-py/pull/1),
  [`13e10fd`](https://github.com/r-near/near-kit-py/commit/13e10fd26d2bf34159fda3dcf3deb3aca5445ddb))

- Raise coverage to ≥90% ([#1](https://github.com/r-near/near-kit-py/pull/1),
  [`13e10fd`](https://github.com/r-near/near-kit-py/commit/13e10fd26d2bf34159fda3dcf3deb3aca5445ddb))


## v1.0.1 (2026-07-21)

### Bug Fixes

- **version**: Keep __version__ in sync with releases
  ([`ef9b077`](https://github.com/r-near/near-kit-py/commit/ef9b077484e6c78319ed0b156bad15a96f7ecbf2))


## v1.0.0 (2026-07-21)

- Initial Release
