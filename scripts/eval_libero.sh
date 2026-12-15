#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == -h || ${1:-} == --help || $# == 0 ]]; then
    cat <<'HELP'
用法: bash scripts/eval_libero.sh CHECKPOINT --output-dir DIR [评估参数...]

示例:
  bash scripts/eval_libero.sh outputs/train/libero_all_clip_reg_world/checkpoint_8000.pt \
    --output-dir outputs/eval/libero_all_clip_reg_world --suite libero_all --episodes 10 --execute-steps 12

评估参数传给 evaluate.py，例如 --tasks、--horizon 和 --video。
LIBERO_ROOT 可指定 LIBERO 源码目录。
POLICY_DEVICE 可指定策略推理设备（默认 cuda）。
POLICY_WEIGHTS 可指定 auto、ema 或 raw（默认 auto）。
POLICY_PYTHON 和 LIBERO_PYTHON 可覆盖默认的 .venv 与 .venv-libero 解释器。
相对路径以 myVLA 项目根目录为准。
HELP
    if (( $# == 0 )); then exit 2; fi
    exit 0
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
checkpoint=$1
shift
[[ -f $checkpoint ]] || { echo "找不到 checkpoint: $checkpoint" >&2; exit 2; }
policy_python=${POLICY_PYTHON:-.venv/bin/python}
libero_python=${LIBERO_PYTHON:-.venv-libero/bin/python}
for python in "$policy_python" "$libero_python"; do
    command -v "$python" >/dev/null || { echo "找不到 Python: $python" >&2; exit 2; }
done
for arg in "$@"; do
    case "$arg" in
        --checkpoint|--checkpoint=*|--policy-url|--policy-url=*|--dataset|--dataset=*)
            echo "此脚本已设置 LIBERO 和本地策略地址，不能另传 $arg" >&2
            exit 2 ;;
    esac
done

if [[ -z ${LIBERO_ROOT:-} && -f ../LIBERO/libero/libero/__init__.py ]]; then
    export LIBERO_ROOT="$PWD/../LIBERO"
fi
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export MUJOCO_GL=${MUJOCO_GL:-egl}

server_log=$(mktemp -t myvla-libero-server.XXXXXX)
server_pid=
client_pid=
cleanup() {
    if [[ -n $client_pid ]]; then
        kill "$client_pid" 2>/dev/null || true
        wait "$client_pid" 2>/dev/null || true
    fi
    if [[ -n $server_pid ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "策略服务日志: $server_log"
"$policy_python" -m myvla.policy_server --checkpoint "$checkpoint" \
    --host 127.0.0.1 --port 0 --device "${POLICY_DEVICE:-cuda}" \
    --weights "${POLICY_WEIGHTS:-auto}" >"$server_log" 2>&1 &
server_pid=$!

# Port 0 asks the OS for an available port. The server reports it after loading the model.
ready_pattern="^Serving libero at \('127\.0\.0\.1', ([0-9]+)\)$"
deadline=$((SECONDS + 180))
while :; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "策略服务启动失败。" >&2
        tail -n 30 "$server_log" >&2
        exit 1
    fi
    ready_line=$(tail -n 1 "$server_log")
    if [[ $ready_line =~ $ready_pattern ]]; then
        url="http://127.0.0.1:${BASH_REMATCH[1]}"
        break
    fi
    if [[ $ready_line == "Serving "* ]] || (( SECONDS >= deadline )); then
        echo "未能启动 LIBERO 策略服务。" >&2
        tail -n 30 "$server_log" >&2
        exit 1
    fi
    sleep 0.25
done

echo "策略服务已就绪: $url"
"$libero_python" src/myvla/evaluate.py --dataset libero --policy-url "$url" "$@" &
client_pid=$!
status=0
wait "$client_pid" || status=$?
client_pid=
exit "$status"
