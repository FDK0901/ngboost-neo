#!/bin/bash
# Run tools/linux_selftest.sh in a fresh Ubuntu container on this machine (Docker):
# Linux with this machine's architecture, without a cloud machine.
#   tools/linux_container_selftest.sh [COMPILER]      COMPILER: g++-14 (default), g++, clang++ ...
#   NGB_PLATFORM=linux/amd64 tools/linux_container_selftest.sh    another architecture, emulated (slow)
# The container gets a copy of the tracked and untracked (not ignored) files and is
# removed at the end.
cd "$(dirname "$0")/.." || exit 1
CXX_NAME=${1:-g++-14}
NAME=ngboost-neo-selftest-$$
trap 'docker rm -f "$NAME" >/dev/null 2>&1' EXIT
docker run -d ${NGB_PLATFORM:+--platform "$NGB_PLATFORM"} --name "$NAME" ubuntu:24.04 sleep 28800 >/dev/null ||
  { echo "the container did not start"; exit 1; }
tmp=$(mktemp -t ngbsrc.XXXXXX)
git ls-files -co --exclude-standard -z | COPYFILE_DISABLE=1 tar --null -T - -czf "$tmp"
docker cp "$tmp" "$NAME":/root/src.tgz >/dev/null
rm -f "$tmp"
docker exec "$NAME" bash -c "apt-get update -qq >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential $CXX_NAME curl git ca-certificates >/dev/null 2>&1; mkdir -p /root/ngboost-neo && tar -xzf /root/src.tgz -C /root/ngboost-neo 2>/dev/null; cd /root/ngboost-neo && CXX=$CXX_NAME tools/linux_selftest.sh 2>&1 | grep -vE 'note: parameter passing|In file included|^ +from /root|dd_real.h|^\[[0-9]+/[0-9]+\]'"
