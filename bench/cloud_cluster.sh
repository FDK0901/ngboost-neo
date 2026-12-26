#!/bin/bash
# Distributed training on a few cloud machines: N spot VMs (tools/cloud_vm.sh),
# one worker on each, the tracker on the first. Checks that the workers build
# the single-process model, measures how the fit scales, and kills a worker to
# see that the others stop. The machines are deleted at the end.
#   bench/cloud_cluster.sh [N=4] [MACHINE_TYPE=n2-standard-8]
set -u
N=${1:-4}
TYPE=${2:-n2-standard-8}
cd "$(dirname "$0")/.." || exit 1
export NGB_ZONE=${NGB_ZONE:-us-central1-a}
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
vm() { echo "ngbtest-c$1"; }
NAMES=$(for i in $(seq 0 $((N - 1))); do vm "$i"; done)
TMP=$(mktemp -d)
# shellcheck disable=SC2086
trap 'tools/cloud_vm.sh down $NAMES; rm -rf "$TMP"' EXIT
run() { tools/cloud_vm.sh run "$@" 2>&1 | grep -v "Using private SSH"; }

for i in $(seq 0 $((N - 1))); do
  tools/cloud_vm.sh up "$(vm "$i")" "$TYPE" ubuntu-2404-lts-amd64 ubuntu-os-cloud >/dev/null 2>&1 &
done
wait
tools/cloud_vm.sh push "$(vm 0)"
run "$(vm 0)" "sudo apt-get update -qq >/dev/null 2>&1; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential cmake ninja-build >/dev/null 2>&1
  cd ngboost-neo && cmake -S . -B build-lib -G Ninja -DNGB_BUILD_PYTHON=OFF -DNGB_BUILD_LIB=ON >/dev/null &&
  cmake --build build-lib --target ngboost_cli 2>&1 | grep -E 'error' -A5; cp build-lib/ngboost ~/ngboost && lscpu | sed -n 's/^Model name: *//p' && nproc"
gcloud compute scp --zone "$NGB_ZONE" "$(vm 0):ngboost" "$TMP/ngboost" >/dev/null 2>&1
for i in $(seq 1 $((N - 1))); do
  gcloud compute scp --zone "$NGB_ZONE" "$TMP/ngboost" "$(vm "$i"):ngboost" >/dev/null 2>&1 &
done
wait
IP=$(gcloud compute instances describe "$(vm 0)" --zone "$NGB_ZONE" --format='value(networkInterfaces[0].networkIP)')
PORT=9099

# dist WORKERS ROWS FEATURES OPTIONS...: one worker per machine, each with its share of the rows
dist() {
  local w=$1 rows=$2 feat=$3
  shift 3
  run "$(vm 0)" "nohup ./ngboost tracker --workers $w --port $PORT --timeout 120 >tracker.log 2>&1 </dev/null &"
  sleep 2
  for r in $(seq 0 $((w - 1))); do
    run "$(vm "$r")" "./ngboost train synthetic:$rows,$feat,1 --rows $((rows * r / w)):$((rows * (r + 1) / w)) $* \
      n_workers=$w worker_rank=$r tracker_host=$IP tracker_port=$PORT --model dist$w.ngb" >"$TMP/w$r.log" 2>&1 &
  done
  wait
  echo "workers=$w rows=$rows features=$feat: $(grep -h fit_seconds "$TMP/w0.log" || tail -1 "$TMP/w0.log")"
}

OPTS="n_estimators=30 learning_rate=0.1 max_depth=6 tree_method=hist"
echo "== the model of one process, from $N workers (1,000,000 rows x 50)"
run "$(vm 0)" "./ngboost train synthetic:1000000,50,1 $OPTS --model single.ngb | grep fit_seconds; ./ngboost predict synthetic:20000,50,2 --model single.ngb --what params | md5sum"
dist "$N" 1000000 50 "$OPTS"
run "$(vm 0)" "./ngboost predict synthetic:20000,50,2 --model dist$N.ngb --what params | md5sum"

echo "== the same 4,000,000 rows x 50 on more and more machines"
w=1
while [ "$w" -le "$N" ]; do
  dist "$w" 4000000 50 "$OPTS"
  w=$((w * 2))
done
echo "== 2,000,000 rows x 50 per machine"
w=1
while [ "$w" -le "$N" ]; do
  dist "$w" $((2000000 * w)) 50 "$OPTS"
  w=$((w * 2))
done

echo "== a worker is killed in the middle of a fit"
run "$(vm 0)" "nohup ./ngboost tracker --workers $N --port $PORT --timeout 120 >tracker.log 2>&1 </dev/null &"
sleep 2
for r in $(seq 0 $((N - 1))); do
  run "$(vm "$r")" "./ngboost train synthetic:$((500000 * N)),50,1 --rows $((500000 * r)):$((500000 * (r + 1))) n_estimators=100000 \
    tree_method=hist n_workers=$N worker_rank=$r tracker_host=$IP tracker_port=$PORT; echo exit=\$?" >"$TMP/k$r.log" 2>&1 &
done
sleep 25
began=$(date +%s)
run "$(vm $((N - 1)))" "pkill -9 -x ngboost"
wait
echo "the other workers ended $(($(date +%s) - began)) s after the kill:"
for r in $(seq 0 $((N - 2))); do echo "  worker $r: $(tail -2 "$TMP/k$r.log" | tr '\n' ' ' | cut -c1-200)"; done
run "$(vm 0)" "sleep 2; pgrep -x ngboost >/dev/null && echo '  the tracker is still running' || echo \"  the tracker ended: \$(tail -1 tracker.log | cut -c1-160)\""
