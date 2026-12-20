# Contributing to adelica

Start from current `main`. Link substantial work to an issue and keep each
commit focused. The first planned feature branch is `feature/shared-index-costs`
for [coordinate-based costs](https://github.com/uberfap/adelica/issues/1).

## Mathematical changes

Cite the definition and state its assumptions. Give a worked example with an
independent expected result. Test degenerate configurations and invalid input.
For approximations, explain the tolerance and sources of numerical error.
Separate experimental evidence from proofs and certified bounds.

## Checks

Use stable Rust with rustfmt and Clippy. Run these from the repository root.

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --workspace --locked
cargo doc --workspace --locked --no-deps
```

Include the commands and results in the pull request. CI checks Linux and
Windows. Keep examples, the lockfile and the unreleased changelog current.

## Releases

Use Semantic Versioning. A version in Cargo.toml is a development target
until released. For each candidate, review the milestone, reconcile the
manifest and lockfile, date the changelog and check the exact commit on both
platforms. Inspect `cargo package --locked --list` and run `cargo package --locked`.
After release approval, tag the verified commit as `v<version>` and verify
the tag, release notes and any registry publication separately.
