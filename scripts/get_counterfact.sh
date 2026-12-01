#!/bin/sh
# Download CounterFact and check the sha256 recorded for the I4 run.
# The file is not part of this repository. See THIRD_PARTY.md.
set -eu
cd "$(dirname "$0")/.."
url="https://rome.baulab.info/data/dsets/counterfact.json"
dest="data/counterfact.json"
expected="d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"
mkdir -p data
curl -fsSL -o "$dest" "$url"
if command -v shasum >/dev/null 2>&1; then
  actual=$(shasum -a 256 "$dest" | awk '{print $1}')
else
  actual=$(sha256sum "$dest" | awk '{print $1}')
fi
if [ "$actual" != "$expected" ]; then
  echo "sha256 mismatch: $actual" >&2
  exit 1
fi
echo "ok $actual"
