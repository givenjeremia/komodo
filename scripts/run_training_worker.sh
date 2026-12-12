#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_dir=$(dirname -- "$script_dir")
cd "$project_dir"

# Compose passes these variables into the container. For direct script runs,
# load the project .env only when REMOTE_GPU_ENABLED was not exported.
if [ "${REMOTE_GPU_ENABLED+x}" != "x" ] && [ -f .env ]; then
    set -a
    . ./.env
    set +a
fi

if [ "${REMOTE_GPU_ENABLED:-0}" = "1" ]; then
    : "${REMOTE_GPU_HOST:?Set REMOTE_GPU_HOST to the Chidori GPU server address}"
    remote_gpu_port="${REMOTE_GPU_PORT:-43211}"
    worker_concurrency="${KMA_WORKER_MAX_CONCURRENT:-1}"

    client_os=$(uname -s)
    client_arch=$(uname -m)
    if [ "$client_os" != "Linux" ] || [ "$client_arch" != "x86_64" ]; then
        printf 'ERROR: Chidori client requires Linux x86_64; current client is %s %s. Run this worker on the Linux VPS (or its Docker container), not this machine.\n' \
            "$client_os" "$client_arch" >&2
        exit 1
    fi

    printf 'Training worker: remote GPU via Chidori at %s:%s\n' \
        "$REMOTE_GPU_HOST" "$remote_gpu_port"
    chidori run \
        --server "${REMOTE_GPU_HOST}:${remote_gpu_port}" \
        python -c 'import torch; print("PyTorch CUDA build:", torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable through Chidori; check the CUDA-enabled PyTorch client, Chidori server, and network port"; print("Chidori GPU connection OK:", torch.cuda.get_device_name(0))'
    exec chidori run \
        --server "${REMOTE_GPU_HOST}:${remote_gpu_port}" \
        python manage.py run_training_worker_gpu \
        --require-gpu \
        --max-concurrent "${worker_concurrency}"
fi

printf 'Training worker: CPU mode (REMOTE_GPU_ENABLED=%s)\n' \
    "${REMOTE_GPU_ENABLED:-0}"
exec python manage.py run_training_worker
