# Security policy

## Supported versions

Security fixes are developed on the default branch and released as a new
patch version of the latest release on
[crates.io](https://crates.io/crates/gguf-rs-lib). Earlier releases are not
maintained.

| Version | Supported |
| --- | --- |
| Default branch | Yes |
| Latest published release | Yes |
| Any earlier release | No; upgrade to the latest |

Upgrading from `0.2.x` is a breaking change; see the
[migration note](CHANGELOG.md#migration-from-02x).

## Report a vulnerability

Use
[GitHub private vulnerability reporting](https://github.com/ThreatFlux/gguf/security/advisories/new).
Do not open a public issue for an undisclosed vulnerability.

Include, when available:

- the affected crate/CLI version, features, target, and Rust version;
- a minimal reproducer or carefully minimized GGUF file;
- the expected and observed behavior;
- impact and realistic attack preconditions;
- sanitizer, Miri, backtrace, or crash output;
- whether the issue has been disclosed anywhere else.

Do not include private model weights or third-party secrets. If a reproducer is
sensitive, describe it first so maintainers can arrange an appropriate
transfer.

## Relevant security boundaries

Reports are especially useful for:

- memory-safety or soundness problems, including the optional memory-map path;
- parser panics, hangs, unchecked allocation, or arithmetic errors caused by
  untrusted files;
- validation bypasses that allow out-of-bounds or overlapping tensor ranges;
- malicious archive or path handling in the CLI;
- dependency or release-process compromises.

A file being unsupported by this crate, semantically invalid for a model
architecture, or numerically poor is not by itself a vulnerability. The crate
does not execute models, authenticate publishers, or provide a cryptographic
integrity format.

See [safety and validation](docs/safety-and-validation.md) for the checks the
current parser performs and the guarantees it does not provide.

## Disclosure

Please allow maintainers time to investigate and prepare a fix before public
disclosure. Maintainers will coordinate advisories and credit with reporters
when practical.
