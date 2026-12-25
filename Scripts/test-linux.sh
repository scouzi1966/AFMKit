#!/usr/bin/env bash
# SwiftPM deletes the tracked Apple Package.resolved when resolving the dependency-free
# Linux graph. Use a disposable manifest directory so tests leave that file untouched.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp "$root/Package.swift" "$work/"
ln -s "$root/Sources" "$work/Sources"
ln -s "$root/Tests" "$work/Tests"
swift test --package-path "$work" "$@"
