#!/bin/bash
# On a fresh Debian / Ubuntu machine: install what the build needs (compiler
# through apt, everything else below the home directory), build the Python
# module and libngboost, and run every CPU test suite, each part at the same
# time. Prints one line per part and the failures.
#   tools/linux_selftest.sh [--rust]
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
if ! command -v g++ >/dev/null || ! command -v curl >/dev/null; then
  sudo apt-get update -qq >/dev/null 2>&1
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential curl >/dev/null 2>&1
fi
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh 2>/dev/null | sh >/dev/null 2>&1
(cd tools/refenv && uv sync -q 2>&1 | tail -3)
export PATH=$ROOT/tools/refenv/.venv/bin:$PATH PYTHONPATH=$ROOT/python
echo "cpu: $(lscpu | sed -n 's/^Model name: *//p' | head -1) ($(uname -m), $(nproc) threads)"
echo "simd: $(grep -o -w -E 'avx512[a-z_0-9]*|avx2|sve2?|asimd' /proc/cpuinfo | sort -u | tr '\n' ' ')"
(cmake -S . -B build -G Ninja >/dev/null && cmake --build build 2>&1 | grep -E "error|FAILED" -A6 | head -30) &
(cmake -S . -B build-lib -G Ninja -DNGB_BUILD_PYTHON=OFF -DNGB_BUILD_TESTS=ON >/dev/null &&
  cmake --build build-lib 2>&1 | grep -E "error|FAILED" -A6 | head -30) &
if [ "$1" = "--rust" ] && ! command -v cargo >/dev/null; then
  curl -sSf https://sh.rustup.rs 2>/dev/null | sh -s -- -y --profile minimal >/dev/null 2>&1
fi
wait
python - <<'PY'
import numpy, scipy, sklearn
from ngboost_neo import _core, _native
print("numpy", numpy.__version__, "scipy", scipy.__version__, "scikit-learn", sklearn.__version__)
print("math and lapack bound for the exact mode:", _native.ensure_numpy_backends(), _core.lapack_backend())
PY
O=$(mktemp -d)
files=(tests/parity/test_*.py)
for i in 0 1 2 3; do
  part=()
  for ((j = i; j < ${#files[@]}; j += 4)); do
    [ "${files[$j]}" = tests/parity/test_libngboost.py ] || part+=("${files[$j]}")
  done
  python -m pytest "${part[@]}" -q >"$O/parity$i" 2>&1 &
done
python -m pytest tests/parity/test_libngboost.py -q >"$O/libngboost_vs_reference" 2>&1 &
python -m pytest tests/hist -q >"$O/hist" 2>&1 &
(cd tests/python && python -m pytest . -o addopts="" -q >"$O/reference_suite" 2>&1) &
(cd build-lib && ctest >"$O/ctest" 2>&1) &
[ "$1" = "--rust" ] && (cd rust && cargo test --release 2>&1 | grep -E "^error|test result|FAILED|panicked" >"$O/rust") &
wait
for f in "$O"/*; do
  echo "$(basename "$f"): $(grep -E 'passed|failed|tests passed|test result: .* [1-9][0-9]* passed|error' "$f" | tail -1)"
  grep -E "^FAILED|^ERROR" "$f" | cut -c1-170 | head -40
done
rm -rf "$O"
