#!/usr/bin/env bash
# 轨 3：运行官方 data-apis/array-api-tests 黑盒标准合规测试套件（float64 核心子集）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CACHE_DIR="${TMPDIR:-/tmp}/tutorlang-array-api-tests"

echo "== 1. 构建 Rust np_eval_bridge (release)"
cd "$REPO_ROOT"
cargo build -p tutorlang-starlark --example np_eval_bridge --release --quiet

TARGET_DIR="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
BRIDGE_BIN="$TARGET_DIR/release/examples/np_eval_bridge"
if [[ ! -x "$BRIDGE_BIN" ]]; then
  echo "ERROR: bridge binary not found at $BRIDGE_BIN" >&2
  exit 1
fi

echo "== 2. 准备官方 data-apis/array-api-tests 与独立 uv 虚拟环境"
if [[ ! -d "$CACHE_DIR/repo/.git" ]]; then
  mkdir -p "$CACHE_DIR"
  git clone --depth 1 https://github.com/data-apis/array-api-tests.git "$CACHE_DIR/repo"
fi
if [[ ! -d "$CACHE_DIR/repo/array-api/spec/2023.12" ]]; then
  git -C "$CACHE_DIR/repo" submodule update --init --depth 1
fi

if [[ ! -x "$CACHE_DIR/venv/bin/pytest" ]] || ! "$CACHE_DIR/venv/bin/python" -c "import ndindex, pytest_jsonreport" 2>/dev/null; then
  uv venv "$CACHE_DIR/venv" --python 3.12 --allow-existing
  uv pip install --python "$CACHE_DIR/venv/bin/python" -r "$CACHE_DIR/repo/requirements.txt"
fi

echo "== 3. 运行官方 Array API Standard 黑盒测试（Hypothesis 随机属性测试）"
export PYTHONPATH="$SCRIPT_DIR:$CACHE_DIR/repo"
export ARRAY_API_TESTS_MODULE="array_api_adapter"
export ARRAY_API_TESTS_API_VERSION="2023.12"
export ARRAY_API_TESTS_SKIP_DTYPES="uint8,uint16,uint32,uint64,int8,int16,int32,float32,complex64"
export TUTORLANG_NP_BRIDGE="$BRIDGE_BIN"

cd "$CACHE_DIR/repo"
exec "$CACHE_DIR/venv/bin/pytest" \
  -p array_api_float64_plugin \
  --hypothesis-seed=20261126 \
  --max-examples=20 \
  --disable-extension=fft \
  -k "(test_abs or test_acos or test_asin or test_atan or test_atan2 or test_ceil or test_cos or test_cosh or test_exp or test_floor or test_log or test_log10 or test_round or test_sign or test_sin or test_sinh or test_sqrt or test_tan or test_tanh or test_add or test_subtract or test_multiply or test_divide or test_positive or test_negative) and not acosh and not asinh and not atanh and not expm1 and not log1p and not log2 and not logaddexp and not floor_divide and not logical and not signbit and not iadd and not isub and not imul and not itruediv and not __" \
  array_api_tests/test_operators_and_elementwise_functions.py \
  "$@"
