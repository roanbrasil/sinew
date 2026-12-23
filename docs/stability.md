# API Stability, SemVer, and MSRV Policy

This document defines what constitutes Sinew's public API, how breaking changes
are managed before and after `1.0.0`, and how the Minimum Supported Rust Version
(MSRV) is maintained.

## Public API Surface

The following are considered part of the **public API** for every published
workspace crate (`sinew-*`):

- All `pub` modules, types, traits, functions, methods, constants, and
  re-exports that are not marked `#[doc(hidden)]`.
- Required trait methods and default behavior documented in rustdoc.
- Feature flags listed in each crate's `Cargo.toml` (renaming or removing a
  feature is a breaking change).
- Wire/serialization formats explicitly documented as stable (e.g. checkpoint
  envelopes, trace JSON schemas, A2UI v1.0 messages).

The following are **excluded** from stability guarantees:

- Items marked `#[doc(hidden)]` or living in private/internal modules.
- Crates under `samples/*` and fuzz targets under `fuzz/`.
- Experimental APIs explicitly labeled as unstable in rustdoc.
- Debug (`std::fmt::Debug`) output formatting.
- Exact error message strings (match on error variants or methods instead).

## Semantic Versioning

Sinew follows [Semantic Versioning 2.0.0](https://semver.org/) as interpreted
by Cargo.

### Pre-1.0 (`0.x.y`)

- While the workspace is on `0.1.0`, breaking changes may land in minor
  versions (`0.x.0`).
- Patch releases (`0.x.y`) contain only backwards-compatible bug fixes,
  documentation updates, and internal improvements.
- Breaking changes are documented in `CHANGELOG.md` under **Breaking Changes**
  with migration notes.

### Post-1.0 (`x.y.z`)

- **Major (`x.0.0`)**: breaking changes to the public API or MSRV policy.
- **Minor (`1.y.0`)**: backwards-compatible additions and deprecations.
- **Patch (`1.y.z`)**: backwards-compatible bug fixes and security patches.

## `#[non_exhaustive]` Usage

Public enums and option/config structs that are expected to gain new variants
or fields over time should be annotated with `#[non_exhaustive]`. This lets
Sinew add variants or fields in minor releases without breaking downstream
exhaustive matches or struct literals.

When constructing a `#[non_exhaustive]` struct, prefer the provided builder
or `Default` implementation.

## Deprecation Window

Before removing or changing a stable public item:

1. Mark it with `#[deprecated(since = "x.y.z", note = "use ... instead")]`.
2. Keep the deprecated item compiling and working for at least **one minor
   release** (and at least **3 months** post-1.0) before removal.
3. Record the deprecation and its replacement in `CHANGELOG.md`.

## MSRV Policy

The current workspace MSRV is **`1.94`** (declared in `Cargo.toml` under
`[workspace.package].rust-version` and verified by the `msrv` CI job in
`.github/workflows/ci.yml`).

- Sinew targets the **N-2 stable** Rust toolchain policy: the MSRV may lag at
  most two stable releases behind the latest stable Rust release.
- MSRV bumps are allowed only when needed for security fixes, required
  dependency updates, or language features that meaningfully simplify the
  public API or maintenance burden.
- Bumping the MSRV is treated as a **minor** version change (post-1.0) and is
  called out in `CHANGELOG.md` and release notes.

## Automated Checks

CI verifies:

- `msrv` job: runs `cargo check --workspace --all-features` on the declared
  MSRV (`1.94`).
- `lint`, `test`, `docs`, `deny`, and `coverage` jobs run on every PR.
- `cargo-semver-checks` is intended to run on pull requests against the last
  published release once crates are published to crates.io (and can be run
  locally against a git baseline with
  `cargo semver-checks --baseline-rev origin/main`).
