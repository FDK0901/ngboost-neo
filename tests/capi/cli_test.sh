#!/bin/sh
# The command-line program end to end: a fit from a CSV file, a distributed fit
# that has to give the single-process model, and a failing worker, which must
# end the session instead of leaving the others waiting.
#   cli_test.sh PATH_TO_ngboost
set -e
BIN="$1"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cd "$TMP"
OPTS="n_estimators=15 learning_rate=0.1 tree_method=hist col_sample=0.6 max_depth=4"

start_tracker() { # N LOG
  "$BIN" tracker --workers "$1" --timeout 60 >"$2" 2>&1 &
  TRACKER=$!
  for _ in $(seq 100); do
    grep -q port= "$2" && break
    sleep 0.1
  done
  PORT=$(sed -n 's/^port=//p' "$2")
}

# ---- a file with names, a missing value and a weight column
{
  echo "a,b,w,y"
  i=0
  while [ $i -lt 200 ]; do
    echo "$((i % 7)),$(( (i * 37) % 11 )).5,$((1 + i % 3)),$(( (i % 7) * 2 + (i * 37) % 11 ))"
    i=$((i + 1))
  done
  echo ",3.5,1,9"
} >data.csv
"$BIN" train data.csv --target y --weight w n_estimators=30 learning_rate=0.2 --model csv.ngb >csv.log
"$BIN" predict data.csv --target y --weight w --model csv.ngb >csv.out 2>csv.score
[ "$(wc -l <csv.out)" -eq 201 ]
grep -q "score=" csv.score

# ---- one process, and three workers that each hold a third of the rows
"$BIN" train synthetic:3000,6,7 $OPTS --model single.ngb >single.log
"$BIN" predict synthetic:500,6,8 --model single.ngb --what params >single.csv
start_tracker 3 tracker.log
PIDS=""
for r in 0 1 2; do
  "$BIN" train synthetic:3000,6,7 --rows $((r * 1000)):$(((r + 1) * 1000)) $OPTS \
    n_workers=3 worker_rank=$r tracker_port="$PORT" --model w$r.ngb >w$r.log 2>&1 &
  PIDS="$PIDS $!"
done
for p in $PIDS; do wait "$p"; done
wait "$TRACKER"
for r in 0 1 2; do
  "$BIN" predict synthetic:500,6,8 --model w$r.ngb --what params >w$r.csv
  cmp single.csv w$r.csv
done

# ---- a worker whose data does not fit: everybody ends with an error, at once
start_tracker 2 failing.log
began=$(date +%s)
"$BIN" train synthetic:1000,6,7 $OPTS n_workers=2 worker_rank=0 tracker_port="$PORT" >f0.log 2>&1 &
A=$!
"$BIN" train synthetic:1000,5,7 $OPTS n_workers=2 worker_rank=1 tracker_port="$PORT" >f1.log 2>&1 &
B=$!
if wait $A; then exit 1; fi
if wait $B; then exit 1; fi
if wait "$TRACKER"; then exit 1; fi
[ $(($(date +%s) - began)) -lt 30 ]
grep -q "different numbers of features" f0.log
echo "command-line tests passed"
