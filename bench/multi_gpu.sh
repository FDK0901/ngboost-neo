#!/usr/bin/env bash
# Strong scaling over the GPUs of one Linux machine: builds ngboost-neo there
# and fits the same data on 1, 2, 4, ... of them. Meant for a rented machine
# with several equal GPUs:
#
#     git clone <this repository> && cd ngboost-neo
#     bench/multi_gpu.sh                      # NVIDIA; BACKEND=rocm for AMD
#     ROWS=16000000 FEATURES=50 bench/multi_gpu.sh
#
# Needs git, a C++ compiler, curl, and the CUDA toolkit (nvcc) or ROCm. Installs
# only below the repository (uv and the locked environment). GPUS overrides the
# number of devices found; OVERSUBSCRIBE=1 lets workers share device 0.
set -euo pipefail
cd "$(dirname "$0")/.."
BACKEND=${BACKEND:-cuda} ROWS=${ROWS:-8000000} FEATURES=${FEATURES:-20} ITERS=${ITERS:-20}
export PATH=$PWD/.tools:/usr/local/cuda/bin:/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/rocm/lib:${LD_LIBRARY_PATH:-}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/.tools" UV_NO_MODIFY_PATH=1 sh
(cd tools/refenv && uv sync -q)
V=$PWD/tools/refenv/.venv; export PATH=$V/bin:$PATH PYTHONPATH=$PWD/python
[ "$BACKEND" = cuda ] && OPTION=-DNGB_USE_CUDA=ON || OPTION=-DNGB_USE_HIP=ON
B=build-$([ "$BACKEND" = cuda ] && echo cuda || echo hip)
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$V/bin/python" $OPTION >/dev/null
cmake --build "$B" | tail -1
FOUND=$(python - "$BACKEND" <<'PY'
import sys
from ngboost_neo import _core
n = 0
while not _core.device_info(f"{sys.argv[1]}:{n}")["problem"]:
    n += 1
print(n)
PY
)
GPUS=${GPUS:-$FOUND}
echo "$GPUS GPU(s), $ROWS x $FEATURES, $ITERS iterations"
n=1
while [ "$n" -le "$GPUS" ]; do
  if [ "$n" = 1 ]; then
    python bench/scale_worker.py work - 0 0 1 "$BACKEND:0" "$ROWS" "$FEATURES" "$ITERS"
  else
    port_file=$(mktemp)
    python bench/scale_worker.py hub "$n" > "$port_file" & hub=$!
    until [ -s "$port_file" ]; do sleep 0.2; done
    port=$(head -1 "$port_file")
    pids=()
    for ((r = 0; r < n; r++)); do
      device=$([ "${OVERSUBSCRIBE:-0}" = 1 ] && echo 0 || echo "$r")
      python bench/scale_worker.py work 127.0.0.1 "$port" "$r" "$n" "$BACKEND:$device" "$ROWS" "$FEATURES" "$ITERS" & pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    wait "$hub"; rm -f "$port_file"
  fi
  n=$((n * 2))
done
