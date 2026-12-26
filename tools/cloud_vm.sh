#!/bin/sh
# Throwaway Google Cloud machines for tests on hardware we do not own (Arm,
# AVX-512, several GPUs, a cluster). Needs the gcloud CLI, logged in, with a
# project set. Machines are spot instances that delete themselves after
# NGB_VM_HOURS (default 3) whatever happens here; `down` deletes them at once.
#
#   tools/cloud_vm.sh up NAME MACHINE_TYPE IMAGE_FAMILY IMAGE_PROJECT [more flags for `instances create`]
#   tools/cloud_vm.sh push NAME            the working tree (tracked and new files) to ~/ngboost-neo
#   tools/cloud_vm.sh run NAME 'COMMAND'
#   tools/cloud_vm.sh down NAME...
#   tools/cloud_vm.sh list                 the machines this script made that still exist
#
# NGB_ZONE picks the zone (default us-central1-a).
set -e
ZONE="${NGB_ZONE:-us-central1-a}"
HOURS="${NGB_VM_HOURS:-3}"
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cmd="${1:?usage: tools/cloud_vm.sh up|push|run|down|list ...}"
shift
ssh_do() { gcloud compute ssh "$1" --zone "$ZONE" --command "$2" -- -o ConnectTimeout=20 -o ServerAliveInterval=30 -q; }
case "$cmd" in
  up)
    name="$1" type="$2" family="$3" project="$4"
    shift 4
    gcloud compute instances create "$name" --zone "$ZONE" --machine-type "$type" \
      --image-family "$family" --image-project "$project" --boot-disk-size "${NGB_VM_DISK:-40}GB" \
      --provisioning-model SPOT --instance-termination-action DELETE --max-run-duration "${HOURS}h" \
      --labels purpose=ngboost-neo-test "$@" >/dev/null
    for _ in $(seq 1 40); do
      if ssh_do "$name" true 2>/dev/null; then exit 0; fi
      sleep 6
    done
    echo "no ssh connection to $name" >&2
    exit 1
    ;;
  push)
    name="$1"
    tmp="$(mktemp -t ngbsrc.XXXXXX)"
    (cd "$ROOT" && git ls-files -co --exclude-standard -z | COPYFILE_DISABLE=1 tar --null -T - -czf "$tmp")
    gcloud compute scp --zone "$ZONE" "$tmp" "$name:ngbsrc.tgz" >/dev/null
    rm -f "$tmp"
    ssh_do "$name" "mkdir -p ngboost-neo && tar -xzf ngbsrc.tgz -C ngboost-neo 2>/dev/null && rm ngbsrc.tgz"
    ;;
  run)
    ssh_do "$1" "$2"
    ;;
  down)
    gcloud compute instances delete "$@" --zone "$ZONE" >/dev/null 2>&1 || true
    ;;
  list)
    gcloud compute instances list --filter "labels.purpose=ngboost-neo-test" \
      --format "table(name,zone.basename(),machineType.basename(),status,creationTimestamp)"
    ;;
  *)
    echo "unknown command $cmd" >&2
    exit 1
    ;;
esac
