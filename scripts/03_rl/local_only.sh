#!/usr/bin/env bash
# Run a smoke command inside its own unprivileged, loopback-only Linux network.
# This is not a GPU ownership gate. CUDA stays hidden unless the caller pins it.
set -euo pipefail
if [[ ${1:-} != -- ]] || (( $# < 2 )); then
    echo "usage: bash scripts/03_rl/local_only.sh -- COMMAND [ARG ...]" >&2
    exit 2
fi
shift
if [[ -z ${RAY_TMPDIR:-} || ! -d $RAY_TMPDIR || -L $RAY_TMPDIR || ! -O $RAY_TMPDIR ||
      -n $(find "$RAY_TMPDIR" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo "RAY_TMPDIR must point to a new, empty directory owned by the caller" >&2
    exit 2
fi
host_namespace=$(readlink /proc/self/ns/net)
exec unshare --user --map-current-user --keep-caps --net sh -ec '
    host_namespace=$1
    shift
    test "$(readlink /proc/self/ns/net)" != "$host_namespace"
    ip link set lo up
    test "$(ip -o link show | wc -l)" -eq 1
    test -z "$(ip route show table main)"
    test -z "$(ip -6 route show table main)"
    exec setpriv --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs env -i         HOME="$HOME" PATH="$PATH"         SQL_RL_EMBEDDING_CUDA="${SQL_RL_EMBEDDING_CUDA:-}" PYTHONPATH="${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"         RAY_TMPDIR="$RAY_TMPDIR" RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER=0         HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled         PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"         MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" MAX_JOBS="${MAX_JOBS:-2}" "$@"
' sh "$host_namespace" "$@"
