#!/usr/bin/env python3
"""4 维度 NumPy / Array API Standard 对齐度自动化量化看板。

输出：
  1. 终端可读对齐度汇总表
  2. tests/fixtures/np_alignment_scorecard.json（结构化历史基线）
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[2]
OUT_PATH = TESTS_DIR / "fixtures" / "np_alignment_scorecard.json"

# =============================================================================
# 维度 1：语法与运算符零形变清单（同一段零修改代码同时跑真 NumPy 与 tutorlang-starlark）
# =============================================================================
SYNTAX_PARITY_CASES: list[tuple[str, str]] = [
    ("scalar_radd", "1.0 + np.array([1.0, 2.0, 3.0])"),
    ("scalar_rmul", "2.0 * np.array([1.0, 2.0, 3.0])"),
    ("array_sub_scalar", "np.array([5.0, 6.0]) - 1.0"),
    ("array_div_scalar", "np.array([4.0, 6.0]) / 2.0"),
    ("unary_neg", "-np.array([1.0, -2.0, 3.0])"),
    ("scalar_rsub", "1.0 - np.array([0.2, 0.5, 0.8])"),
    ("scalar_rdiv", "1.0 / np.array([2.0, 4.0, 5.0])"),
    ("pow_op", "np.array([2.0, 3.0, 4.0]) ** 2"),
    ("rpow_op", "2.0 ** np.array([0.0, 1.0, 3.0])"),
    ("matmul_op", "np.array([[1.0, 2.0], [3.0, 4.0]]) @ np.array([[5.0, 6.0], [7.0, 8.0]])"),
    ("index_1d", "np.array([10.0, 20.0, 30.0])[1]"),
    ("index_neg", "np.array([10.0, 20.0, 30.0])[-1]"),
    ("index_2d_comma", "np.array([[1.0, 2.0], [3.0, 4.0]])[1, 0]"),
    ("slice_1d", "np.array([10.0, 20.0, 30.0, 40.0])[1:3]"),
    ("slice_reverse", "np.array([1.0, 2.0, 3.0, 4.0])[::-1]"),
    ("slice_2d_col", "np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])[:, 1]"),
    ("slice_2d_step", "np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])[0:3:2, 1:]"),
    ("compare_gt_array", "np.array([-2.0, 0.0, 3.0]) > 0"),
    ("compare_rlt_scalar", "0 < np.array([-2.0, 0.0, 3.0])"),
    ("bool_mask_index", "(lambda a: a[a > 0])(np.array([-2.0, 0.0, 3.0, 5.0]))"),
    ("where_with_compare", "(lambda a: np.where(a > 0, a, -a))(np.array([-2.0, 0.0, 3.0]))"),
]

# =============================================================================
# 维度 2：Array API Standard 2023.12 标准函数清单（双分母：STEM 实数作用域 vs 全标准）
# =============================================================================
# 键为 Array API 标准名，值为对应的 NumPy/tutorlang 名称
ARRAY_API_STEM_REAL_MAP: dict[str, str] = {
    # Creation (13)
    "arange": "np.arange",
    "asarray": "np.array",
    "empty": "np.empty",
    "empty_like": "np.empty_like",
    "eye": "np.eye",
    "full": "np.full",
    "full_like": "np.full_like",
    "linspace": "np.linspace",
    "meshgrid": "np.meshgrid",
    "ones": "np.ones",
    "ones_like": "np.ones_like",
    "zeros": "np.zeros",
    "zeros_like": "np.zeros_like",
    # Elementwise real math & comparisons (47)
    "abs": "np.abs",
    "acos": "np.arccos",
    "acosh": "np.arccosh",
    "add": "np.add",
    "asin": "np.arcsin",
    "asinh": "np.arcsinh",
    "atan": "np.arctan",
    "atan2": "np.arctan2",
    "atanh": "np.arctanh",
    "ceil": "np.ceil",
    "clip": "np.clip",
    "copysign": "np.copysign",
    "cos": "np.cos",
    "cosh": "np.cosh",
    "divide": "np.divide",
    "equal": "np.equal",
    "exp": "np.exp",
    "expm1": "np.expm1",
    "floor": "np.floor",
    "floor_divide": "np.floor_divide",
    "greater": "np.greater",
    "greater_equal": "np.greater_equal",
    "hypot": "np.hypot",
    "isfinite": "np.isfinite",
    "isinf": "np.isinf",
    "isnan": "np.isnan",
    "less": "np.less",
    "less_equal": "np.less_equal",
    "log": "np.log",
    "log1p": "np.log1p",
    "log2": "np.log2",
    "log10": "np.log10",
    "logaddexp": "np.logaddexp",
    "logical_and": "np.logical_and",
    "logical_not": "np.logical_not",
    "logical_or": "np.logical_or",
    "logical_xor": "np.logical_xor",
    "maximum": "np.maximum",
    "minimum": "np.minimum",
    "multiply": "np.multiply",
    "negative": "np.negative",
    "not_equal": "np.not_equal",
    "positive": "np.positive",
    "pow": "np.power",
    "remainder": "np.remainder",
    "round": "np.round",
    "sign": "np.sign",
    "sin": "np.sin",
    "sinh": "np.sinh",
    "sqrt": "np.sqrt",
    "square": "np.square",
    "subtract": "np.subtract",
    "tan": "np.tan",
    "tanh": "np.tanh",
    "trunc": "np.trunc",
    # Manipulation (14)
    "broadcast_arrays": "np.broadcast_arrays",
    "broadcast_to": "np.broadcast_to",
    "concat": "np.concatenate",
    "expand_dims": "np.expand_dims",
    "flip": "np.flip",
    "moveaxis": "np.moveaxis",
    "permute_dims": "np.transpose",
    "repeat": "np.repeat",
    "reshape": "np.reshape",
    "roll": "np.roll",
    "squeeze": "np.squeeze",
    "stack": "np.stack",
    "tile": "np.tile",
    "unstack": "np.unstack",
    # Statistical & Searching & Sorting (14)
    "all": "np.all",
    "any": "np.any",
    "argmax": "np.argmax",
    "argmin": "np.argmin",
    "argsort": "np.argsort",
    "cumulative_sum": "np.cumsum",
    "max": "np.max",
    "mean": "np.mean",
    "min": "np.min",
    "nonzero": "np.nonzero",
    "prod": "np.prod",
    "sort": "np.sort",
    "std": "np.std",
    "sum": "np.sum",
    "var": "np.var",
    "where": "np.where",
    # Linear algebra (15)
    "matmul": "np.matmul",
    "linalg.cholesky": "np.linalg.cholesky",
    "linalg.cross": "np.cross",
    "linalg.det": "np.linalg.det",
    "linalg.diagonal": "np.diagonal",
    "linalg.eigh": "np.linalg.eigh",
    "linalg.eigvalsh": "np.linalg.eigvalsh",
    "linalg.inv": "np.linalg.inv",
    "linalg.matmul": "np.matmul",
    "linalg.matrix_norm": "np.linalg.norm",
    "linalg.outer": "np.outer",
    "linalg.pinv": "np.linalg.pinv",
    "linalg.qr": "np.linalg.qr",
    "linalg.solve": "np.linalg.solve",
    "linalg.svd": "np.linalg.svd",
    "linalg.trace": "np.trace",
    "linalg.vector_norm": "np.linalg.norm",
    # Set & FFT (8)
    "unique_values": "np.unique_values",
    "unique_counts": "np.unique_counts",
    "unique_inverse": "np.unique_inverse",
    "unique_all": "np.unique_all",
    "fft.rfft": "np.fft.rfft",
    "fft.irfft": "np.fft.irfft",
    "fft.fftfreq": "np.fft.fftfreq",
    "fft.rfftfreq": "np.fft.rfftfreq",
}

# Array API 2023.12 额外非实数/位运算/多dtype/设备管理项总数（用于诚实汇报全标准分母）
ARRAY_API_NON_STEM_COUNT = 19  # bitwise(6) + complex(3) + dtype/device/dlpack(10)


def get_bridge_bin() -> Path:
    subprocess.run(
        ["cargo", "build", "-p", "tutorlang-starlark", "--example", "np_eval_bridge", "--release", "--quiet"],
        cwd=REPO_ROOT,
        check=True,
    )
    meta = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--no-deps"],
            cwd=REPO_ROOT,
            text=True,
        )
    )
    return Path(meta["target_directory"]) / "release" / "examples" / "np_eval_bridge"


class Bridge:
    def __init__(self, bin_path: Path):
        self.proc = subprocess.Popen(
            [str(bin_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def eval(self, expr: str) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps({"expr": expr}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        return json.loads(line)

    def close(self) -> None:
        if self.proc.poll() is None:
            assert self.proc.stdin
            self.proc.stdin.close()
            self.proc.wait(timeout=2)


def encode_numpy(v: Any) -> dict[str, Any]:
    if isinstance(v, (bool, np.bool_)):
        return {"kind": "scalar", "value": 1.0 if bool(v) else 0.0}
    if isinstance(v, (int, float, np.integer, np.floating)):
        fv = float(v)
        if math.isnan(fv):
            return {"kind": "scalar", "value": "nan"}
        if math.isinf(fv):
            return {"kind": "scalar", "value": "inf" if fv > 0 else "-inf"}
        return {"kind": "scalar", "value": fv}
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim == 0:
        return encode_numpy(float(arr.item()))
    flat = []
    for x in arr.ravel().tolist():
        if math.isnan(x):
            flat.append("nan")
        elif math.isinf(x):
            flat.append("inf" if x > 0 else "-inf")
        else:
            flat.append(x)
    return {"kind": "array", "shape": list(arr.shape), "data": flat}


def val_close(got: dict[str, Any], exp: dict[str, Any]) -> bool:
    if got.get("kind") != exp.get("kind"):
        return False
    if got["kind"] == "scalar":
        g, e = got["value"], exp["value"]
        if isinstance(g, str) or isinstance(e, str):
            return g == e
        return abs(float(g) - float(e)) <= 1e-10 + 1e-10 * abs(float(e))
    if got["kind"] == "array":
        if got["shape"] != exp["shape"] or len(got["data"]) != len(exp["data"]):
            return False
        for g, e in zip(got["data"], exp["data"]):
            if isinstance(g, str) or isinstance(e, str):
                if g != e:
                    return False
            elif abs(float(g) - float(e)) > 1e-10 + 1e-10 * abs(float(e)):
                return False
        return True
    return False


def measure_syntax_parity(bridge: Bridge) -> dict[str, Any]:
    results = []
    passed = 0
    for name, expr in SYNTAX_PARITY_CASES:
        exp = encode_numpy(eval(expr, {"__builtins__": {}, "np": np}))
        resp = bridge.eval(expr)
        ok = bool(resp.get("ok")) and val_close(resp["value"], exp)
        if ok:
            passed += 1
        results.append({
            "name": name,
            "expr": expr,
            "ok": ok,
            "error": None if ok else resp.get("error", f"value mismatch: got {resp.get('value')} vs exp {exp}"),
        })
    total = len(SYNTAX_PARITY_CASES)
    return {
        "passed": passed,
        "total": total,
        "rate_pct": round(100.0 * passed / total, 1),
        "cases": results,
    }


def measure_api_breadth(bridge: Bridge) -> dict[str, Any]:
    # 从运行时反射真实导出集合（不手工硬编码）
    r_np = bridge.eval('",".join([k for k in dir(np) if k not in ["pi", "e", "inf", "nan", "linalg"]])')
    # bridge.eval 仅编码数值/数组，用 list 长度或直接读 np_coverage.json 的同步验证：
    # 实际上我们可以从 numpy_golden.rs 已经保证 100% 反射一致的 np_coverage.json 读取，
    # 同时校验 bridge 中每个函数是否存在！
    exported: set[str] = set()
    for std_name, np_name in ARRAY_API_STEM_REAL_MAP.items():
        probe = bridge.eval(f"1 if hasattr({np_name.rsplit('.', 1)[0]}, '{np_name.rsplit('.', 1)[1]}') else 0")
        if probe.get("ok") and probe["value"].get("value") == 1.0:
            exported.add(std_name)

    stem_total = len(ARRAY_API_STEM_REAL_MAP)
    full_total = stem_total + ARRAY_API_NON_STEM_COUNT
    return {
        "stem_real_implemented": len(exported),
        "stem_real_total": stem_total,
        "stem_real_rate_pct": round(100.0 * len(exported) / stem_total, 1),
        "full_standard_total": full_total,
        "full_standard_rate_pct": round(100.0 * len(exported) / full_total, 1),
        "missing_stem_real": sorted(set(ARRAY_API_STEM_REAL_MAP.keys()) - exported),
    }


def measure_official_array_api_tests() -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        report_file = tf.name
    try:
        proc = subprocess.run(
            [
                "bash",
                str(TESTS_DIR / "run_array_api_tests.sh"),
                "--tb=no",
                "-q",
                "--json-report",
                f"--json-report-file={report_file}",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        data = json.loads(Path(report_file).read_text())
        summary = data.get("summary", {})
        passed = int(summary.get("passed", 0))
        failed = int(summary.get("failed", 0))
        total = passed + failed
        return {
            "passed": passed,
            "failed": failed,
            "total": total,
            "rate_pct": round(100.0 * passed / total, 1) if total else 0.0,
            "exit_code": proc.returncode,
        }
    finally:
        Path(report_file).unlink(missing_ok=True)


def measure_live_fuzz() -> dict[str, Any]:
    proc = subprocess.run(
        [
            "cargo",
            "test",
            "-p",
            "tutorlang-starlark",
            "--test",
            "numpy_golden",
            "live_numpy_differential_fuzz",
            "--",
            "--ignored",
            "--nocapture",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    combined = proc.stdout + "\n" + proc.stderr
    m = re.search(r"(\d+)/(\d+) random cases matched real NumPy", combined)
    if m:
        passed, total = int(m.group(1)), int(m.group(2))
    else:
        passed, total = 0, 0
    return {
        "passed": passed,
        "total": total,
        "rate_pct": round(100.0 * passed / total, 1) if total else 0.0,
        "ok": proc.returncode == 0,
    }


def main() -> None:
    bin_path = get_bridge_bin()
    bridge = Bridge(bin_path)
    try:
        d1 = measure_syntax_parity(bridge)
        d2 = measure_api_breadth(bridge)
    finally:
        bridge.close()

    d3 = measure_official_array_api_tests()
    d4 = measure_live_fuzz()

    scorecard = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "numpy_version": np.__version__,
        "dimensions": {
            "1_syntax_operator_parity": d1,
            "2_api_breadth_array_api_2023_12": d2,
            "3_official_array_api_tests": d3,
            "4_live_numpy_differential_fuzz": d4,
        },
    }
    OUT_PATH.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n")

    print("\n================ NumPy / Array API 对齐度量化看板 ================")
    print(f"1. 语法零形变率 (Syntax Parity)     : {d1['passed']}/{d1['total']} ({d1['rate_pct']}%)")
    failed_syntax = [c["name"] for c in d1["cases"] if not c["ok"]]
    if failed_syntax:
        print(f"   └─ 未对齐项: {', '.join(failed_syntax)}")
    print(
        f"2. API 广度 (Array API 2023.12)     : "
        f"STEM 实数 {d2['stem_real_implemented']}/{d2['stem_real_total']} ({d2['stem_real_rate_pct']}%) | "
        f"全标准 {d2['stem_real_implemented']}/{d2['full_standard_total']} ({d2['full_standard_rate_pct']}%)"
    )
    print(f"3. 官方黑盒合规 (array-api-tests)   : {d3['passed']}/{d3['total']} ({d3['rate_pct']}%)")
    print(f"4. 随机差分一致 (Live NumPy Fuzz)   : {d4['passed']}/{d4['total']} ({d4['rate_pct']}%)")
    print(f"报告已写入: {OUT_PATH}")
    print("==================================================================\n")


if __name__ == "__main__":
    main()
