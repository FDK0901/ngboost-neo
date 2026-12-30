#!/bin/bash
# Run every local test suite, in parts at the same time, and print one line per part
# with its failures.
#   tools/run_suites.sh            parity (4 parts), histogram suite on the CPU, the reference's tests
#   tools/run_suites.sh mlx        the histogram suite on the Apple GPU, one file per process at the same time
#   tools/run_suites.sh cuda|rocm  the same on another GPU, one file after the other and without the
#                                  Dask file: several processes at once on a GPU that also drives a
#                                  display have reset it (docs/distributed.md)
#   tools/run_suites.sh alias DIR  the reference's unmodified tests in DIR through the ngboost alias
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
export PATH=$ROOT/tools/refenv/.venv/bin:$PATH PYTHONPATH=$ROOT/python
O=$(mktemp -d)
case "${1:-all}" in
  all)
    files=(tests/parity/test_*.py)
    for i in 0 1 2 3; do
      part=()
      for ((j = i; j < ${#files[@]}; j += 4)); do part+=("${files[$j]}"); done
      python -m pytest "${part[@]}" -q >"$O/parity$i" 2>&1 &
    done
    python -m pytest tests/hist -q >"$O/hist" 2>&1 &
    (cd tests/python && python -m pytest . -o addopts="" -q >"$O/reference_suite" 2>&1) &
    ;;
  alias)
    (cd "$2" && PYTHONPATH=$ROOT/python/ngboost_compat:$ROOT/python python -m pytest . -o addopts="" -q -p no:cacheprovider >"$O/alias" 2>&1) &
    ;;
  mlx)
    for f in tests/hist/test_*.py; do
      python -m pytest "$f" -q --device "$1" >"$O/$(basename "$f" .py)" 2>&1 &
    done
    ;;
  *)
    for f in tests/hist/test_*.py; do
      [ "$(basename "$f")" = test_dask.py ] && continue  # several processes on the GPU at once
      python -m pytest "$f" -q --device "$1" >"$O/$(basename "$f" .py)" 2>&1
    done
    ;;
esac
wait
for f in "$O"/*; do
  echo "$(basename "$f"): $(grep -E '^[0-9]+ (passed|failed)|no tests ran|^=+ .*(passed|failed|error)' "$f" | tail -1)"
  grep -E "^FAILED|^ERROR" "$f" | cut -c1-200
done
rm -rf "$O"
