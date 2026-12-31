# Security Policy

> Primaris handles numerical state and memory-sensitive primitives. Report
> suspected vulnerabilities privately.

## Quick links

[README](README.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [License](LICENSE)

## Reporting a vulnerability

Please report suspected vulnerabilities privately to the project maintainer
instead of opening a public issue. Include the affected revision, component,
impact, reproduction steps and any suggested mitigation.

Reports involving unsafe code, arithmetic, memory ownership or cryptographic
primitives should include the target architecture and toolchain when known.

## Scope

This policy covers the source and documentation contained in `primaris`.
Third-party code and dependencies, if introduced in the future, retain their
own reporting procedures.

## Sensitive byte buffers

[SecretBytes](src/scratch/sensitive.rs) wipes its owned array on drop. Each volatile
write uses the exclusive reference to an initialized byte yielded by the mutable
slice iterator. A compiler fence follows the writes. The comparison routine reads
each pair of initialized bytes through live shared references when the lengths
match. Lengths are public. Neither routine performs pointer arithmetic or retains
a pointer after its borrow ends.

This protects the addressed buffer during normal destruction. It cannot guarantee
erasure of compiler-generated copies, registers or memory after an abort.
The [X25519 implementation](src/scratch/x25519.rs) shares field arithmetic with
Ed25519 and uses the input rules of [RFC 7748](https://www.rfc-editor.org/rfc/rfc7748#section-5).
Test vectors check interoperability. Timing behaviour on each target and resistance
to side channels still require independent review.

## License

This document is distributed under the [MIT License](LICENSE).
