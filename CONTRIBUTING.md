# Contributing to tensor-geometry

Start from current `main`. Link substantial work to an issue and keep each
commit focused. Label each issue by type and use lowercase `tensor-geometry` throughout.
Keep changes focused on the [current release scope](https://github.com/uberfap/tensor-geometry/issues/10).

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
python .github/scripts/verify_package.py
```

The final command uses Python 3 to package a clean checkout and run all
README examples in a temporary Rust project. For cut performance comparisons,
use `cargo run --release --locked --example cut_scan` on both revisions.

Include the commands and results in the pull request. CI checks Linux and
Windows. Keep examples, the lockfile and the unreleased changelog current.

## Releases

Use Semantic Versioning. A version in Cargo.toml is a development target
until released. For each candidate, review the milestone, reconcile the
manifest and lockfile, date the changelog and check the exact commit on both
platforms. Inspect `cargo package --locked --list` and run `cargo package --locked`.

With release authorization, use the exact merge subject
`Release tensor-geometry v<version>` on a PR that changes the package version in
Cargo.toml. The publish workflow checks the subject, sources, current main,
install command and changelog before uploading. The top changelog entry
becomes the release notes. Do not edit an existing tag.

To retry, run **Publish to crates.io** on `main` with the exact version
without a v prefix. Keep the candidate commit at the tip of main until
publication finishes. On both Windows and Linux a clean consumer checks
the registry package against the expected Git SHA and runs the examples.
Only after those checks pass does the workflow create the GitHub release.
Confirm the tag, release type and crates.io version independently.
