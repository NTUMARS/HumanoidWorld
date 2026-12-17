#!/usr/bin/env bash
# Run a command in a private network namespace with its loopback up (SONIC's DDS stays on this rollout's loopback).
# eval_queue.py uses it where bwrap is not installed. As root: unshare --net; otherwise also a user namespace.
set -euo pipefail
if [[ $(id -u) == 0 ]]; then flags=(--net); else flags=(--user --map-root-user --net); fi
exec unshare "${flags[@]}" bash -c 'ip link set lo up && exec "$@"' hb-netns "$@"
