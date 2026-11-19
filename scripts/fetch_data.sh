#!/usr/bin/env bash
# Download the public RANalyzer dataset file used by the paper, pinned to the exact commit
# analyzed, into MATLAB/data/, and verify its SHA-256 checksum.
# Source: https://github.com/wineslab/RANalyzer-Dataset (CC-BY-4.0)
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=32253c890fd05761c7fa205428c2571554f8bd6c
SHA256=39285b531ff24612afba1057c54610e5df130b498eb24e8966fe3e4ee3f7069a
URL="https://raw.githubusercontent.com/wineslab/RANalyzer-Dataset/${COMMIT}/processed-dataset.csv"
mkdir -p MATLAB/data
curl -fL --retry 3 -o MATLAB/data/processed-dataset.csv "$URL"
if command -v sha256sum >/dev/null; then got=$(sha256sum MATLAB/data/processed-dataset.csv | cut -d' ' -f1)
else got=$(shasum -a 256 MATLAB/data/processed-dataset.csv | cut -d' ' -f1); fi
if [ "$got" != "$SHA256" ]; then
  echo "Checksum mismatch: got $got, expected $SHA256" >&2; exit 1
fi
echo "MATLAB/data/processed-dataset.csv verified (SHA-256 $SHA256)"
