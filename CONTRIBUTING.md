# Contributing to Primaris

> Small, explicit changes make low-level code easier to review and safer to use.

## Quick links

[README](README.md) · [Security](SECURITY.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [License](LICENSE)

Thank you for contributing to `primaris`. Changes must preserve its bounded,
predictable and `#![no_std]` design.

## Before changing code

- keep the crate free of external dependencies;
- preserve the public API unless a breaking change is intentional and documented;
- avoid hidden allocation and operating-system assumptions;
- document safety invariants for every unsafe operation;
- add or update tests for behavioural changes.

## Validation

Run these commands from `crates/primaris`:

```bash
cargo check
cargo test
cargo clippy --all-targets -- -D warnings
```

## Documentation

Use clear headings, fenced code blocks with language tags and repository-local
links. Keep examples compatible with `#![no_std]`.

## License

By contributing, you agree that your contribution is provided under the
[MIT License](LICENSE).
