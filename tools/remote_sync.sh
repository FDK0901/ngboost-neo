#!/bin/sh
# Copy the working tree to another machine (for building and testing there).
# Usage: tools/remote_sync.sh [user@]host     -> ~/ngboost-neo on that host
set -e
HOST="${1:?usage: tools/remote_sync.sh [user@]host}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
rsync -a --delete \
  --exclude 'build*/' --exclude '.venv' --exclude '.git' --exclude '__pycache__' \
  --exclude '*.so' --exclude '.pytest_cache' --exclude '.hypothesis' --exclude 'target' --exclude '.tools' \
  "$ROOT/" "$HOST:ngboost-neo/"
