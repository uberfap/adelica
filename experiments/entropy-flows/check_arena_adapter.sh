#!/bin/sh
# Test-only bridge against PR #68; never edits the supplied checkout.
set -eu
if [ "$#" -ne 1 ]; then
    echo "usage: sh check_arena_adapter.sh <checkout-containing-arena-pin>" >&2
    exit 2
fi
pin=a6a69d484894e75ddb364326e05a7711566c6144
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
git -C "$1" cat-file -e "$pin^{commit}"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT HUP INT TERM
git -C "$1" archive --format=tar "$pin" > "$scratch/source.tar"
tar -xf "$scratch/source.tar" -C "$scratch"
rm -- "$scratch/source.tar"
cp -- "$here/src/lib.rs" "$scratch/src/expression/entropy_core.rs"
cp -- "$here/bridge.rs" "$scratch/src/expression/entropy_bridge.rs"
cat >> "$scratch/src/expression/mod.rs" <<'RS'

#[cfg(test)]
#[allow(dead_code)]
mod entropy_core;
#[cfg(test)]
#[allow(dead_code)]
mod entropy_bridge;
RS
cargo test --manifest-path "$scratch/Cargo.toml" --lib --locked entropy_bridge::tests
