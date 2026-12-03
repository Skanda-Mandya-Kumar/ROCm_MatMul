#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
c++ -std=c++17 -include cstddef -Iinclude tests/reference.cpp -o "$tmp/test"
"$tmp/test"
