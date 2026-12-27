#!/usr/bin/env bash
# Single P104-100 (8 GiB) and host experts. See docs/models.md.
set -euo pipefail

usage() {
    echo "Usage: $0 {q4|mix} MODEL.gguf [MMPROJ.gguf]"
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# < 2 || $# > 3 )); then
    usage >&2
    exit 2
fi
case "$1" in
    q4)  cache=4608 ;;
    mix) cache=4096 ;;
    *) usage >&2; exit 2 ;;
esac

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
server=${LLAMA_SERVER:-"$root/build-p104/bin/llama-server"}
[[ -x $server ]] || { echo "Missing llama-server: $server" >&2; exit 1; }
for file in "${@:2}"; do
    [[ -f $file && -r $file ]] || { echo "Cannot read: $file" >&2; exit 1; }
done

profile=cache
vision=(--no-mmproj)
if (( $# == 3 )); then
    profile=static
    vision=(--mmproj "$3" --no-mmproj-offload)
fi
case "${QWEN_PROFILE:-$profile}" in
    static) experts=(-ncmoe 30) ;;
    cache)  experts=(--cpu-moe --moe-cache-mib "$cache" --moe-cache-cpu-share 1) ;;
    *) echo "QWEN_PROFILE must be static or cache" >&2; exit 2 ;;
esac

# Select by UUID so the display GPU can stay outside the CUDA context.
devices=$(nvidia-smi --query-gpu=index,name,uuid,memory.free --format=csv,noheader,nounits)
gpu=
while IFS=',' read -r index name uuid free; do
    [[ $name == *P104-100* ]] || continue
    uuid=${uuid//[[:space:]]/}
    if [[ -v CUDA_VISIBLE_DEVICES && $CUDA_VISIBLE_DEVICES != "$uuid" && $CUDA_VISIBLE_DEVICES != "$index" ]]; then
        continue
    fi
    [[ -z $gpu ]] || { echo "Select one P104-100 with CUDA_VISIBLE_DEVICES" >&2; exit 1; }
    gpu=$uuid
    free_mib=${free//[[:space:]]/}
done <<< "$devices"
[[ -n $gpu ]] || { echo "No P104-100 selected; check CUDA_VISIBLE_DEVICES" >&2; exit 1; }
if [[ ! $free_mib =~ ^[0-9]+$ ]] || (( free_mib < 7700 )); then
    echo "Only $free_mib MiB free on the P104-100; this profile expects an idle 8 GiB card" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="$gpu"
export GGML_CUDA_PASCAL_GRAPHS="${GGML_CUDA_PASCAL_GRAPHS:-1}"
cuda_root=${CUDA_HOME:-}
cmake_cache="$(dirname -- "$server")/../CMakeCache.txt"
if [[ -z $cuda_root && -r $cmake_cache ]]; then
    cuda_root=$(sed -n 's/^CUDAToolkit_ROOT:[^=]*=//p' "$cmake_cache")
fi
if [[ -n $cuda_root ]]; then
    export LD_LIBRARY_PATH="$cuda_root/lib:$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

threads=${QWEN_THREADS:-8}
prefix=()
ui=()
if [[ -n ${QWEN_CPU_LIST:-} ]]; then
    prefix=(taskset -c "$QWEN_CPU_LIST")
fi
if [[ -n ${QWEN_UI:-} ]]; then
    ui=(--path "$QWEN_UI")
fi

exec "${prefix[@]}" "$server" -m "$2" --alias qwen4 --offline \
    --host 127.0.0.1 --port "${QWEN_PORT:-8096}" "${ui[@]}" \
    -ngl 999 -sm none --fit off "${experts[@]}" --no-op-offload \
    --load-mode mmap --lazy-mode on -c 4096 -np 1 -b 256 -ub 128 -fa off \
    -t "$threads" -tb "$threads" --no-context-shift --cache-ram 0 \
    --ctx-checkpoints "${QWEN_CHECKPOINTS:-0}" --jinja --reasoning "${QWEN_REASONING:-off}" \
    "${vision[@]}"
