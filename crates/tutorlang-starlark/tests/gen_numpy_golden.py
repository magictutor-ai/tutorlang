#!/usr/bin/env python3
"""使用真实 Python NumPy 生成 tutorlang-starlark 的黄金差分测试基准与覆盖清单。"""
import json
import math
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).parent / "fixtures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def encode_val(v):
    """将 NumPy 标量/数组编码为 JSON 友好结构（精确保留 NaN / Inf / -Inf 与 shape）。"""
    if isinstance(v, tuple):
        return {"kind": "tuple", "items": [encode_val(x) for x in v]}
    if isinstance(v, (bool, np.bool_)):
        return {"kind": "scalar", "value": 1.0 if bool(v) else 0.0}
    if isinstance(v, (int, np.integer)):
        return {"kind": "scalar", "value": float(int(v))}
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if math.isnan(fv):
            return {"kind": "scalar", "special": "nan"}
        if math.isinf(fv):
            return {"kind": "scalar", "special": "inf" if fv > 0 else "-inf"}
        return {"kind": "scalar", "value": fv}
    arr = np.asarray(v)
    if np.iscomplexobj(arr):
        return {"kind": "tuple", "items": [encode_val(arr.real), encode_val(arr.imag)]}
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim == 0:
        return encode_val(float(arr.item()))
    flat = []
    for x in arr.ravel().tolist():
        if math.isnan(x):
            flat.append("nan")
        elif math.isinf(x):
            flat.append("inf" if x > 0 else "-inf")
        else:
            flat.append(x)
    return {"kind": "array", "shape": list(arr.shape), "data": flat}


# (fn_key, category: basic|shape|edge, starlark_expr, expect_error)
CASES = [
    # --- 1. 创建 ---
    ("np.array", "basic", "np.array([1, 2, 3])", False),
    ("np.array", "shape", "np.array([[1, 2], [3, 4]])", False),
    ("np.array", "edge", "np.array([])", False),

    ("np.zeros", "basic", "np.zeros(4)", False),
    ("np.zeros", "shape", "np.zeros((2, 3))", False),
    ("np.zeros", "edge", "np.zeros(0)", False),

    ("np.ones", "basic", "np.ones(3)", False),
    ("np.ones", "shape", "np.ones((2, 2))", False),
    ("np.ones", "edge", "np.ones((0, 2))", False),

    ("np.full", "basic", "np.full(3, 7.5)", False),
    ("np.full", "shape", "np.full((2, 3), -2.0)", False),
    ("np.full", "edge", "np.full(0, 1.0)", False),

    ("np.eye", "basic", "np.eye(3)", False),
    ("np.eye", "shape", "np.eye(2, 3, 1)", False),
    ("np.eye", "edge", "np.eye(0)", False),

    ("np.arange", "basic", "np.arange(5)", False),
    ("np.arange", "shape", "np.arange(1.0, 5.0, 1.5)", False),
    ("np.arange", "edge", "np.arange(5, 1, 1)", False),
    ("np.arange", "edge", "np.arange(0, 5, 0)", True),

    ("np.linspace", "basic", "np.linspace(0, 1, 5)", False),
    ("np.linspace", "shape", "np.linspace(-2, 2, 4, False)", False),
    ("np.linspace", "edge", "np.linspace(3, 9, 1)", False),
    ("np.linspace", "edge", "np.linspace(0, 1, 0)", False),

    ("np.meshgrid", "basic", "np.meshgrid([1, 2], [10, 20, 30])", False),
    ("np.meshgrid", "shape", "np.meshgrid(np.linspace(-1, 1, 3), np.linspace(0, 2, 2))", False),
    ("np.meshgrid", "edge", "np.meshgrid([5], [6])", False),

    # --- 2. 形状与拼接 ---
    ("np.reshape", "basic", "np.reshape([1, 2, 3, 4, 5, 6], (2, 3))", False),
    ("np.reshape", "shape", "np.reshape([1, 2, 3, 4, 5, 6], (3, -1))", False),
    ("np.reshape", "edge", "np.reshape([1, 2, 3], (2, 2))", True),

    ("np.transpose", "basic", "np.transpose([[1, 2, 3], [4, 5, 6]])", False),
    ("np.transpose", "shape", "np.transpose([1, 2, 3])", False),
    ("np.transpose", "edge", "np.transpose([[7]])", False),

    ("np.concatenate", "basic", "np.concatenate(([1, 2], [3, 4]))", False),
    ("np.concatenate", "shape", "np.concatenate(([[1, 2], [3, 4]], [[5, 6], [7, 8]]), 1)", False),
    ("np.concatenate", "edge", "np.concatenate(())", True),

    ("np.stack", "basic", "np.stack(([1, 2], [3, 4]))", False),
    ("np.stack", "shape", "np.stack(([1, 2], [3, 4]), 1)", False),
    ("np.stack", "edge", "np.stack(([1, 2], [3, 4, 5]))", True),

    ("np.where", "basic", "np.where([1, 0, 1], [10, 20, 30], [-1, -2, -3])", False),
    ("np.where", "shape", "np.where([[1, 0], [0, 1]], 5.0, [[1, 2], [3, 4]])", False),
    ("np.where", "edge", "np.where([0, 0], 1, 2)", False),

    # --- 3. 逐元素 ufunc ---
    ("np.sin", "basic", "np.sin(0.5)", False),
    ("np.sin", "shape", "np.sin([[0.0, np.pi / 2], [np.pi, -np.pi / 2]])", False),
    ("np.sin", "edge", "np.sin([0.0, np.nan])", False),

    ("np.cos", "basic", "np.cos(0.0)", False),
    ("np.cos", "shape", "np.cos([0.0, np.pi / 3, np.pi])", False),
    ("np.cos", "edge", "np.cos(np.nan)", False),

    ("np.tan", "basic", "np.tan(0.25)", False),
    ("np.tan", "shape", "np.tan([-0.5, 0.0, 0.5])", False),
    ("np.tan", "edge", "np.tan(np.nan)", False),

    ("np.arcsin", "basic", "np.arcsin(0.5)", False),
    ("np.arcsin", "shape", "np.arcsin([-1.0, 0.0, 1.0])", False),
    ("np.arcsin", "edge", "np.arcsin(2.0)", False),

    ("np.arccos", "basic", "np.arccos(0.5)", False),
    ("np.arccos", "shape", "np.arccos([-1.0, 0.0, 1.0])", False),
    ("np.arccos", "edge", "np.arccos(-2.0)", False),

    ("np.arctan", "basic", "np.arctan(1.0)", False),
    ("np.arctan", "shape", "np.arctan([-1.0, 0.0, 1.0])", False),
    ("np.arctan", "edge", "np.arctan(np.inf)", False),

    ("np.arctan2", "basic", "np.arctan2(1.0, 1.0)", False),
    ("np.arctan2", "shape", "np.arctan2([[1.0], [-1.0]], [1.0, -1.0])", False),
    ("np.arctan2", "edge", "np.arctan2(0.0, 0.0)", False),

    ("np.sinh", "basic", "np.sinh(1.0)", False),
    ("np.sinh", "shape", "np.sinh([-1.0, 0.0, 1.0])", False),
    ("np.sinh", "edge", "np.sinh(0.0)", False),

    ("np.cosh", "basic", "np.cosh(1.0)", False),
    ("np.cosh", "shape", "np.cosh([-1.0, 0.0, 1.0])", False),
    ("np.cosh", "edge", "np.cosh(0.0)", False),

    ("np.tanh", "basic", "np.tanh(0.5)", False),
    ("np.tanh", "shape", "np.tanh([-2.0, 0.0, 2.0])", False),
    ("np.tanh", "edge", "np.tanh(np.inf)", False),

    ("np.exp", "basic", "np.exp(1.0)", False),
    ("np.exp", "shape", "np.exp([[0.0, 1.0], [-1.0, 2.0]])", False),
    ("np.exp", "edge", "np.exp(-np.inf)", False),

    ("np.log", "basic", "np.log(np.e)", False),
    ("np.log", "shape", "np.log([1.0, 2.0, 10.0])", False),
    ("np.log", "edge", "np.log(-1.0)", False),

    ("np.log10", "basic", "np.log10(100.0)", False),
    ("np.log10", "shape", "np.log10([1.0, 10.0, 1000.0])", False),
    ("np.log10", "edge", "np.log10(0.0)", False),

    ("np.sqrt", "basic", "np.sqrt(9.0)", False),
    ("np.sqrt", "shape", "np.sqrt([[0.0, 4.0], [9.0, 16.0]])", False),
    ("np.sqrt", "edge", "np.sqrt(-1.0)", False),

    ("np.power", "basic", "np.power(2.0, 3.0)", False),
    ("np.power", "shape", "np.power([[1.0, 2.0], [3.0, 4.0]], [2.0, 3.0])", False),
    ("np.power", "edge", "np.power([0.0, 4.0], [0.0, 0.5])", False),

    ("np.abs", "basic", "np.abs(-3.5)", False),
    ("np.abs", "shape", "np.abs([[-1.0, 0.0], [2.5, -4.0]])", False),
    ("np.abs", "edge", "np.abs([-np.inf, np.nan])", False),

    ("np.sign", "basic", "np.sign(-4.2)", False),
    ("np.sign", "shape", "np.sign([-2.0, 0.0, 3.0])", False),
    ("np.sign", "edge", "np.sign(np.nan)", False),

    ("np.floor", "basic", "np.floor(2.7)", False),
    ("np.floor", "shape", "np.floor([-1.2, 0.0, 1.8])", False),
    ("np.floor", "edge", "np.floor(np.nan)", False),

    ("np.ceil", "basic", "np.ceil(2.1)", False),
    ("np.ceil", "shape", "np.ceil([-1.8, 0.0, 1.2])", False),
    ("np.ceil", "edge", "np.ceil(np.nan)", False),

    ("np.round", "basic", "np.round(3.14159, 2)", False),
    ("np.round", "shape", "np.round([0.5, 1.5, 2.5, 3.5])", False),
    ("np.round", "edge", "np.round(np.nan)", False),

    ("np.clip", "basic", "np.clip(5.0, 0.0, 3.0)", False),
    ("np.clip", "shape", "np.clip([[-2.0, 0.5], [3.5, 1.0]], 0.0, 2.0)", False),
    ("np.clip", "edge", "np.clip([np.nan, -1.0], 0.0, 1.0)", False),

    ("np.maximum", "basic", "np.maximum(2.0, 5.0)", False),
    ("np.maximum", "shape", "np.maximum([[1, 4], [3, 2]], [2, 3])", False),
    ("np.maximum", "edge", "np.maximum(np.nan, 1.0)", False),

    ("np.minimum", "basic", "np.minimum(2.0, 5.0)", False),
    ("np.minimum", "shape", "np.minimum([[1, 4], [3, 2]], [2, 3])", False),
    ("np.minimum", "edge", "np.minimum(1.0, np.nan)", False),

    ("np.hypot", "basic", "np.hypot(3.0, 4.0)", False),
    ("np.hypot", "shape", "np.hypot([3.0, 5.0], [4.0, 12.0])", False),
    ("np.hypot", "edge", "np.hypot(0.0, 0.0)", False),

    # --- 4. 插值与多项式 ---
    ("np.interp", "basic", "np.interp(1.5, [0.0, 1.0, 2.0], [0.0, 10.0, 30.0])", False),
    ("np.interp", "shape", "np.interp([-1.0, 0.5, 2.5], [0.0, 1.0, 2.0], [0.0, 10.0, 30.0])", False),
    ("np.interp", "edge", "np.interp(np.nan, [0.0, 1.0], [0.0, 1.0])", False),

    ("np.polyval", "basic", "np.polyval([2.0, -3.0, 1.0], 3.0)", False),
    ("np.polyval", "shape", "np.polyval([1.0, 0.0, -1.0], [-2.0, 0.0, 2.0])", False),
    ("np.polyval", "edge", "np.polyval([5.0], 10.0)", False),

    # --- 5. 归约统计 ---
    ("np.sum", "basic", "np.sum([1, 2, 3, 4])", False),
    ("np.sum", "shape", "np.sum([[1, 2, 3], [4, 5, 6]], 0)", False),
    ("np.sum", "edge", "np.sum([])", False),

    ("np.mean", "basic", "np.mean([2, 4, 6, 8])", False),
    ("np.mean", "shape", "np.mean([[1, 2], [3, 4]], 1)", False),
    ("np.mean", "edge", "np.mean([1.0, np.nan])", False),

    ("np.std", "basic", "np.std([1, 2, 3, 4])", False),
    ("np.std", "shape", "np.std([[1, 3], [2, 6]], 0)", False),
    ("np.std", "edge", "np.std([5.0])", False),

    ("np.var", "basic", "np.var([1, 2, 3, 4])", False),
    ("np.var", "shape", "np.var([[1, 3], [2, 6]], 1)", False),
    ("np.var", "edge", "np.var([5.0])", False),

    ("np.min", "basic", "np.min([3, -2, 7, 1])", False),
    ("np.min", "shape", "np.min([[3, 1], [2, 4]], 0)", False),
    ("np.min", "edge", "np.min([])", True),

    ("np.max", "basic", "np.max([3, -2, 7, 1])", False),
    ("np.max", "shape", "np.max([[3, 1], [2, 4]], 1)", False),
    ("np.max", "edge", "np.max([])", True),

    ("np.argmin", "basic", "np.argmin([3, -2, 7, 1])", False),
    ("np.argmin", "shape", "np.argmin([[3, 1], [2, 0]])", False),
    ("np.argmin", "edge", "np.argmin([])", True),

    ("np.argmax", "basic", "np.argmax([3, -2, 7, 1])", False),
    ("np.argmax", "shape", "np.argmax([[3, 9], [2, 0]])", False),
    ("np.argmax", "edge", "np.argmax([])", True),

    ("np.prod", "basic", "np.prod([2, 3, 4])", False),
    ("np.prod", "shape", "np.prod([[1, 2], [3, 4]], 1)", False),
    ("np.prod", "edge", "np.prod([])", False),

    ("np.cumsum", "basic", "np.cumsum([1, 2, 3, 4])", False),
    ("np.cumsum", "shape", "np.cumsum([[1, 2], [3, 4]])", False),
    ("np.cumsum", "edge", "np.cumsum([])", False),

    # --- 6. 线性代数 ---
    ("np.dot", "basic", "np.dot([1, 2, 3], [4, 5, 6])", False),
    ("np.dot", "shape", "np.dot([[1, 2], [3, 4]], [[5, 6], [7, 8]])", False),
    ("np.dot", "edge", "np.dot([1, 2], [1, 2, 3])", True),

    ("np.matmul", "basic", "np.matmul([[1, 2], [3, 4]], [5, 6])", False),
    ("np.matmul", "shape", "np.matmul([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]])", False),
    ("np.matmul", "edge", "np.matmul(2.0, 3.0)", True),

    ("np.cross", "basic", "np.cross([1, 0, 0], [0, 1, 0])", False),
    ("np.cross", "shape", "np.cross([2, 3, 4], [5, 6, 7])", False),
    ("np.cross", "edge", "np.cross([1, 2, 3, 4], [1, 2, 3, 4])", True),

    ("np.linalg.norm", "basic", "np.linalg.norm([3, 4])", False),
    ("np.linalg.norm", "shape", "np.linalg.norm([3, -4], 1)", False),
    ("np.linalg.norm", "edge", "np.linalg.norm([3, -7, 2], np.inf)", False),

    ("np.linalg.det", "basic", "np.linalg.det([[1, 2], [3, 4]])", False),
    ("np.linalg.det", "shape", "np.linalg.det([[2, 1, 0], [1, 3, 1], [0, 1, 2]])", False),
    ("np.linalg.det", "edge", "np.linalg.det([[1, 2], [2, 4]])", False),

    ("np.linalg.inv", "basic", "np.linalg.inv([[4, 7], [2, 6]])", False),
    ("np.linalg.inv", "shape", "np.linalg.inv([[2, 1, 0], [1, 3, 1], [0, 1, 2]])", False),
    ("np.linalg.inv", "edge", "np.linalg.inv([[1, 2], [2, 4]])", True),

    ("np.linalg.solve", "basic", "np.linalg.solve([[3, 1], [1, 2]], [9, 8])", False),
    ("np.linalg.solve", "shape", "np.linalg.solve([[2, 1], [1, 3]], [[5, 1], [5, 2]])", False),
    ("np.linalg.solve", "edge", "np.linalg.solve([[1, 2], [2, 4]], [1, 2])", True),

    # --- 7. 扩展线性代数 (nalgebra) ---
    ("np.linalg.cholesky", "basic", "np.linalg.cholesky([[4, 2], [2, 3]])", False),
    ("np.linalg.cholesky", "shape", "np.linalg.cholesky([[4, 1, 0], [1, 3, 1], [0, 1, 2]])", False),
    ("np.linalg.cholesky", "edge", "np.linalg.cholesky([[1, 2], [2, 1]])", True),

    ("np.linalg.eigh", "basic", "(lambda r: r[0])(np.linalg.eigh([[4, 1], [1, 3]]))", False),
    ("np.linalg.eigh", "shape", "(lambda r: r[1] @ r[1].T)(np.linalg.eigh([[2, 1, 0], [1, 3, 1], [0, 1, 2]]))", False),
    ("np.linalg.eigh", "edge", "np.linalg.eigh([[1, 2]])", True),

    ("np.linalg.eigvalsh", "basic", "np.linalg.eigvalsh([[4, 1], [1, 3]])", False),
    ("np.linalg.eigvalsh", "shape", "np.linalg.eigvalsh([[2, 1, 0], [1, 3, 1], [0, 1, 2]])", False),
    ("np.linalg.eigvalsh", "edge", "np.linalg.eigvalsh([[5]])", False),

    ("np.linalg.qr", "basic", "(lambda r: r[0] @ r[1])(np.linalg.qr([[1, 2], [3, 4]]))", False),
    ("np.linalg.qr", "shape", "(lambda r: r[0].T @ r[0])(np.linalg.qr([[1, 2], [3, 4], [5, 6]]))", False),
    ("np.linalg.qr", "edge", "np.linalg.qr([1, 2])", True),

    ("np.linalg.svd", "basic", "(lambda r: r[1])(np.linalg.svd([[3, 0], [0, 4]]))", False),
    ("np.linalg.svd", "shape", "(lambda r: r[0] @ (np.reshape(r[1], (2, 1)) * r[2]))(np.linalg.svd([[1, 2], [3, 4], [5, 6]], False))", False),
    ("np.linalg.svd", "edge", "np.linalg.svd([1, 2])", True),

    ("np.linalg.pinv", "basic", "np.linalg.pinv([[4, 7], [2, 6]])", False),
    ("np.linalg.pinv", "shape", "np.linalg.pinv([[1, 2], [3, 4], [5, 6]])", False),
    ("np.linalg.pinv", "edge", "np.linalg.pinv([[1, 2], [2, 4]])", False),

    ("np.outer", "basic", "np.outer([1, 2], [3, 4, 5])", False),
    ("np.outer", "shape", "np.outer([[1, 2], [3, 4]], [10, 20])", False),
    ("np.outer", "edge", "np.outer([], [1, 2])", False),

    ("np.diagonal", "basic", "np.diagonal([[1, 2], [3, 4]])", False),
    ("np.diagonal", "shape", "np.diagonal([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 1)", False),
    ("np.diagonal", "edge", "np.diagonal([[1, 2], [3, 4]], -1)", False),

    ("np.trace", "basic", "np.trace([[1, 2], [3, 4]])", False),
    ("np.trace", "shape", "np.trace([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 1)", False),
    ("np.trace", "edge", "np.trace([[1, 2], [3, 4]], 5)", False),

    # --- 8. 扩展创建 (*_like / empty) ---
    ("np.empty", "basic", "np.zeros_like(np.empty(4))", False),
    ("np.empty", "shape", "np.zeros_like(np.empty((2, 3)))", False),
    ("np.empty", "edge", "np.zeros_like(np.empty(0))", False),

    ("np.empty_like", "basic", "np.zeros_like(np.empty_like([1, 2, 3]))", False),
    ("np.empty_like", "shape", "np.zeros_like(np.empty_like([[1, 2], [3, 4]]))", False),
    ("np.empty_like", "edge", "np.zeros_like(np.empty_like([]))", False),

    ("np.zeros_like", "basic", "np.zeros_like([1, 2, 3])", False),
    ("np.zeros_like", "shape", "np.zeros_like([[1, 2], [3, 4]])", False),
    ("np.zeros_like", "edge", "np.zeros_like([])", False),

    ("np.ones_like", "basic", "np.ones_like([1, 2, 3])", False),
    ("np.ones_like", "shape", "np.ones_like([[1, 2], [3, 4]])", False),
    ("np.ones_like", "edge", "np.ones_like([])", False),

    ("np.full_like", "basic", "np.full_like([1.0, 2.0, 3.0], 7.5)", False),
    ("np.full_like", "shape", "np.full_like([[1.0, 2.0], [3.0, 4.0]], -3.0)", False),
    ("np.full_like", "edge", "np.full_like([], 1.0)", False),

    # --- 9. 扩展逐元素数学、算术、比较与逻辑 ---
    ("np.arccosh", "basic", "np.arccosh(2.0)", False),
    ("np.arccosh", "shape", "np.arccosh([1.0, 2.0, 10.0])", False),
    ("np.arccosh", "edge", "np.arccosh(0.5)", False),

    ("np.arcsinh", "basic", "np.arcsinh(1.5)", False),
    ("np.arcsinh", "shape", "np.arcsinh([-2.0, 0.0, 2.0])", False),
    ("np.arcsinh", "edge", "np.arcsinh(0.0)", False),

    ("np.arctanh", "basic", "np.arctanh(0.5)", False),
    ("np.arctanh", "shape", "np.arctanh([-0.5, 0.0, 0.5])", False),
    ("np.arctanh", "edge", "np.arctanh(2.0)", False),

    ("np.expm1", "basic", "np.expm1(1.0)", False),
    ("np.expm1", "shape", "np.expm1([-1.0, 0.0, 1e-8])", False),
    ("np.expm1", "edge", "np.expm1(0.0)", False),

    ("np.log1p", "basic", "np.log1p(1.0)", False),
    ("np.log1p", "shape", "np.log1p([0.0, 1e-8, 2.0])", False),
    ("np.log1p", "edge", "np.log1p(-2.0)", False),

    ("np.log2", "basic", "np.log2(8.0)", False),
    ("np.log2", "shape", "np.log2([1.0, 2.0, 16.0])", False),
    ("np.log2", "edge", "np.log2(0.0)", False),

    ("np.logaddexp", "basic", "np.logaddexp(1.0, 2.0)", False),
    ("np.logaddexp", "shape", "np.logaddexp([[1.0, 2.0]], [[3.0], [4.0]])", False),
    ("np.logaddexp", "edge", "np.logaddexp(-np.inf, 2.0)", False),

    ("np.square", "basic", "np.square(-3.0)", False),
    ("np.square", "shape", "np.square([[-2.0, 0.0], [3.0, 4.0]])", False),
    ("np.square", "edge", "np.square([])", False),

    ("np.trunc", "basic", "np.trunc(-2.9)", False),
    ("np.trunc", "shape", "np.trunc([-2.7, -0.2, 0.8, 3.9])", False),
    ("np.trunc", "edge", "np.trunc(0.0)", False),

    ("np.positive", "basic", "np.positive(-3.5)", False),
    ("np.positive", "shape", "np.positive([[-1.0, 2.0]])", False),
    ("np.positive", "edge", "np.positive([])", False),

    ("np.negative", "basic", "np.negative(3.5)", False),
    ("np.negative", "shape", "np.negative([[-1.0, 2.0]])", False),
    ("np.negative", "edge", "np.negative([])", False),

    ("np.copysign", "basic", "np.copysign(3.0, -1.0)", False),
    ("np.copysign", "shape", "np.copysign([1.0, -2.0, 3.0], [-1.0, 1.0, -1.0])", False),
    ("np.copysign", "edge", "np.copysign(5.0, 1.0)", False),

    ("np.isnan", "basic", "np.isnan(np.nan)", False),
    ("np.isnan", "shape", "np.isnan([0.0, np.nan, np.inf])", False),
    ("np.isnan", "edge", "np.isnan(1.0)", False),

    ("np.isinf", "basic", "np.isinf(np.inf)", False),
    ("np.isinf", "shape", "np.isinf([-np.inf, 0.0, np.nan, np.inf])", False),
    ("np.isinf", "edge", "np.isinf(1.0)", False),

    ("np.isfinite", "basic", "np.isfinite(1.0)", False),
    ("np.isfinite", "shape", "np.isfinite([-np.inf, 0.0, np.nan, 42.0])", False),
    ("np.isfinite", "edge", "np.isfinite(np.nan)", False),

    ("np.add", "basic", "np.add(2.0, 3.0)", False),
    ("np.add", "shape", "np.add([[1, 2]], [[10], [20]])", False),
    ("np.add", "edge", "np.add([], [])", False),

    ("np.subtract", "basic", "np.subtract(5.0, 2.0)", False),
    ("np.subtract", "shape", "np.subtract([[10, 20]], [[1], [2]])", False),
    ("np.subtract", "edge", "np.subtract([], [])", False),

    ("np.multiply", "basic", "np.multiply(2.0, 3.5)", False),
    ("np.multiply", "shape", "np.multiply([[1, 2]], [[3], [4]])", False),
    ("np.multiply", "edge", "np.multiply([], [])", False),

    ("np.divide", "basic", "np.divide(7.0, 2.0)", False),
    ("np.divide", "shape", "np.divide([[10.0, 20.0]], [[2.0], [5.0]])", False),
    ("np.divide", "edge", "np.divide(1.0, 0.0)", False),

    ("np.floor_divide", "basic", "np.floor_divide(7.0, 2.0)", False),
    ("np.floor_divide", "shape", "np.floor_divide([-7.0, -2.0, 7.0], 2.0)", False),
    ("np.floor_divide", "edge", "np.floor_divide([], [])", False),

    ("np.remainder", "basic", "np.remainder(7.0, 3.0)", False),
    ("np.remainder", "shape", "np.remainder([-7.0, -1.0, 7.0], 3.0)", False),
    ("np.remainder", "edge", "np.remainder(6.0, 3.0)", False),

    ("np.equal", "basic", "np.equal(2.0, 2.0)", False),
    ("np.equal", "shape", "np.equal([1, 2, 3], [1, 0, 3])", False),
    ("np.equal", "edge", "np.equal(np.nan, np.nan)", False),

    ("np.not_equal", "basic", "np.not_equal(2.0, 3.0)", False),
    ("np.not_equal", "shape", "np.not_equal([1, 2, 3], [1, 0, 3])", False),
    ("np.not_equal", "edge", "np.not_equal(np.nan, np.nan)", False),

    ("np.less", "basic", "np.less(1.0, 2.0)", False),
    ("np.less", "shape", "np.less([1, 2, 3], 2)", False),
    ("np.less", "edge", "np.less(2.0, 2.0)", False),

    ("np.less_equal", "basic", "np.less_equal(2.0, 2.0)", False),
    ("np.less_equal", "shape", "np.less_equal([1, 2, 3], 2)", False),
    ("np.less_equal", "edge", "np.less_equal(3.0, 2.0)", False),

    ("np.greater", "basic", "np.greater(3.0, 2.0)", False),
    ("np.greater", "shape", "np.greater([1, 2, 3], 2)", False),
    ("np.greater", "edge", "np.greater(2.0, 2.0)", False),

    ("np.greater_equal", "basic", "np.greater_equal(2.0, 2.0)", False),
    ("np.greater_equal", "shape", "np.greater_equal([1, 2, 3], 2)", False),
    ("np.greater_equal", "edge", "np.greater_equal(1.0, 2.0)", False),

    ("np.logical_and", "basic", "np.logical_and(1.0, 0.0)", False),
    ("np.logical_and", "shape", "np.logical_and([0, 1, 2], [1, 1, 0])", False),
    ("np.logical_and", "edge", "np.logical_and(0.0, 0.0)", False),

    ("np.logical_or", "basic", "np.logical_or(1.0, 0.0)", False),
    ("np.logical_or", "shape", "np.logical_or([0, 1, 0], [0, 0, 2])", False),
    ("np.logical_or", "edge", "np.logical_or(0.0, 0.0)", False),

    ("np.logical_xor", "basic", "np.logical_xor(1.0, 1.0)", False),
    ("np.logical_xor", "shape", "np.logical_xor([0, 1, 1, 0], [0, 0, 1, 1])", False),
    ("np.logical_xor", "edge", "np.logical_xor(0.0, 0.0)", False),

    ("np.logical_not", "basic", "np.logical_not(0.0)", False),
    ("np.logical_not", "shape", "np.logical_not([0.0, 1.0, -2.5])", False),
    ("np.logical_not", "edge", "np.logical_not(1.0)", False),

    # --- 10. 扩展形状变换、广播、排序与搜索 ---
    ("np.broadcast_to", "basic", "np.broadcast_to([1, 2, 3], (2, 3))", False),
    ("np.broadcast_to", "shape", "np.broadcast_to([[1], [2]], (2, 3))", False),
    ("np.broadcast_to", "edge", "np.broadcast_to([1, 2], (3,))", True),

    ("np.broadcast_arrays", "basic", "np.broadcast_arrays([1, 2, 3], [[10], [20]])", False),
    ("np.broadcast_arrays", "shape", "np.broadcast_arrays([[1]], [10, 20])", False),
    ("np.broadcast_arrays", "edge", "np.broadcast_arrays([1, 2], [1, 2, 3])", True),

    ("np.expand_dims", "basic", "np.expand_dims([1, 2, 3], 0)", False),
    ("np.expand_dims", "shape", "np.expand_dims([[1, 2], [3, 4]], -1)", False),
    ("np.expand_dims", "edge", "np.expand_dims([1, 2], 5)", True),

    ("np.squeeze", "basic", "np.squeeze([[[1, 2, 3]]])", False),
    ("np.squeeze", "shape", "np.squeeze([[[1], [2]]], 0)", False),
    ("np.squeeze", "edge", "np.squeeze([[1, 2], [3, 4]], 0)", True),

    ("np.flip", "basic", "np.flip([1, 2, 3, 4])", False),
    ("np.flip", "shape", "np.flip([[1, 2], [3, 4]], 0)", False),
    ("np.flip", "edge", "np.flip([[1, 2], [3, 4]])", False),

    ("np.roll", "basic", "np.roll([1, 2, 3, 4, 5], 2)", False),
    ("np.roll", "shape", "np.roll([[1, 2, 3], [4, 5, 6]], -1, 1)", False),
    ("np.roll", "edge", "np.roll([], 3)", False),

    ("np.moveaxis", "basic", "np.moveaxis([[1, 2, 3], [4, 5, 6]], 0, 1)", False),
    ("np.moveaxis", "shape", "np.moveaxis([[[1, 2], [3, 4]]], 2, 0)", False),
    ("np.moveaxis", "edge", "np.moveaxis([1, 2], 0, 3)", True),

    ("np.repeat", "basic", "np.repeat([1, 2, 3], 2)", False),
    ("np.repeat", "shape", "np.repeat([[1, 2], [3, 4]], 2, 0)", False),
    ("np.repeat", "edge", "np.repeat([1, 2], 0)", False),

    ("np.tile", "basic", "np.tile([1, 2], 3)", False),
    ("np.tile", "shape", "np.tile([[1, 2], [3, 4]], (2, 1))", False),
    ("np.tile", "edge", "np.tile([1, 2], (2, 2))", False),

    ("np.unstack", "basic", "np.unstack(np.array([[1, 2], [3, 4]]))", False),
    ("np.unstack", "shape", "np.unstack(np.array([[1, 2, 3], [4, 5, 6]]), axis=1)", False),
    ("np.unstack", "edge", "np.unstack(np.array([[1, 2]]), axis=0)", False),

    ("np.all", "basic", "np.all([1, 2, 3])", False),
    ("np.all", "shape", "np.all([[1, 0], [1, 1]], 1)", False),
    ("np.all", "edge", "np.all([])", False),

    ("np.any", "basic", "np.any([0, 0, 2])", False),
    ("np.any", "shape", "np.any([[0, 0], [0, 1]], 1)", False),
    ("np.any", "edge", "np.any([])", False),

    ("np.sort", "basic", "np.sort([3, 1, 4, 1, 5])", False),
    ("np.sort", "shape", "np.sort([[3, 1], [4, 2]], 0)", False),
    ("np.sort", "edge", "np.sort([3.0, np.nan, 1.0])", False),

    ("np.argsort", "basic", "np.argsort([3, 1, 4, 2])", False),
    ("np.argsort", "shape", "np.argsort([[3, 1], [4, 2]], 1)", False),
    ("np.argsort", "edge", "np.argsort([3.0, np.nan, 1.0])", False),

    ("np.nonzero", "basic", "np.nonzero([0, 2, 0, -3])", False),
    ("np.nonzero", "shape", "np.nonzero([[0, 1], [2, 0]])", False),
    ("np.nonzero", "edge", "np.nonzero([0, 0, 0])", False),

    # --- 11. 集合去重 (unique_*) ---
    ("np.unique_values", "basic", "np.sort(np.unique_values([3, 1, 2, 1, 3]))", False),
    ("np.unique_values", "shape", "np.sort(np.unique_values([[4, 2], [2, 1]]))", False),
    ("np.unique_values", "edge", "np.unique_values([])", False),

    ("np.unique_counts", "basic", "np.unique_counts([3, 1, 2, 1, 3, 3])", False),
    ("np.unique_counts", "shape", "np.unique_counts([[1, 2], [2, 2]])", False),
    ("np.unique_counts", "edge", "np.unique_counts([])", False),

    ("np.unique_inverse", "basic", "np.unique_inverse([3, 1, 2, 1])", False),
    ("np.unique_inverse", "shape", "np.unique_inverse([[2, 1], [1, 3]])", False),
    ("np.unique_inverse", "edge", "np.unique_inverse([5])", False),

    ("np.unique_all", "basic", "np.unique_all([3, 1, 2, 1, 3])", False),
    ("np.unique_all", "shape", "np.unique_all([[2, 1], [1, 3]])", False),
    ("np.unique_all", "edge", "np.unique_all([7])", False),

    # --- 12. FFT 频谱变换 (rustfft) ---
    ("np.fft.rfft", "basic", "np.fft.rfft([1, 2, 3, 4])", False),
    ("np.fft.rfft", "shape", "np.fft.rfft([0, 1, 0, -1, 0, 1, 0, -1])", False),
    ("np.fft.rfft", "edge", "np.fft.rfft([])", True),

    ("np.fft.irfft", "basic", "np.fft.irfft(np.fft.rfft([1, 2, 3, 4]))", False),
    ("np.fft.irfft", "shape", "np.fft.irfft(np.fft.rfft([1, 2, 3, 4, 5]), 5)", False),
    ("np.fft.irfft", "edge", "np.fft.irfft([])", True),

    ("np.fft.fftfreq", "basic", "np.fft.fftfreq(4)", False),
    ("np.fft.fftfreq", "shape", "np.fft.fftfreq(5, 0.5)", False),
    ("np.fft.fftfreq", "edge", "np.fft.fftfreq(0)", True),

    ("np.fft.rfftfreq", "basic", "np.fft.rfftfreq(4)", False),
    ("np.fft.rfftfreq", "shape", "np.fft.rfftfreq(5, 0.25)", False),
    ("np.fft.rfftfreq", "edge", "np.fft.rfftfreq(0)", True),

    # --- 13. 高频物理/统计教学函数 ---
    ("np.diff", "basic", "np.diff([1, 2, 4, 7, 0])", False),
    ("np.diff", "shape", "np.diff([[1, 3, 6], [0, 5, 6]], 1, 1)", False),
    ("np.diff", "edge", "np.diff([1, 4, 9, 16], 2)", False),

    ("np.gradient", "basic", "np.gradient([1, 2, 4, 7, 11])", False),
    ("np.gradient", "shape", "np.gradient([[1, 2, 6], [3, 4, 5]])", False),
    ("np.gradient", "edge", "np.gradient([1, 2, 4, 7], 0.5)", False),

    ("np.polyfit", "basic", "np.polyfit([0, 1, 2, 3], [1, 3, 5, 7], 1)", False),
    ("np.polyfit", "shape", "np.polyfit([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4], 2)", False),
    ("np.polyfit", "edge", "np.polyfit([], [], 1)", True),

    ("np.histogram", "basic", "np.histogram([1, 2, 1], 3, (0, 3))", False),
    ("np.histogram", "shape", "np.histogram([0, 1, 2, 3, 4], 4)", False),
    ("np.histogram", "edge", "np.histogram([], 3, (0, 3))", False),

    ("np.percentile", "basic", "np.percentile([10, 20, 30, 40, 50], 50)", False),
    ("np.percentile", "shape", "np.percentile([10, 20, 30, 40, 50], [0, 25, 75, 100])", False),
    ("np.percentile", "edge", "np.percentile([], 50)", True),
]


def main():
    records = []
    for fn_key, category, expr, expect_error in CASES:
        if expect_error:
            try:
                _ = eval(expr, {"np": np})
            except Exception:
                pass
            records.append({
                "fn": fn_key,
                "category": category,
                "expr": expr,
                "expect_error": True,
                "expected": None,
            })
        else:
            val = eval(expr, {"np": np})
            records.append({
                "fn": fn_key,
                "category": category,
                "expr": expr,
                "expect_error": False,
                "expected": encode_val(val),
            })

    golden = {
        "numpy_version": np.__version__,
        "case_count": len(records),
        "cases": records,
    }
    (OUT_DIR / "numpy_golden.json").write_text(
        json.dumps(golden, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    implemented = sorted({c[0] for c in CASES})
    coverage = {
        "standard": "Python Array API Standard (STEM core subset)",
        "numpy_version": np.__version__,
        "implemented_count": len(implemented),
        "implemented": implemented,
        "planned": [
            "np.fft.rfft",
            "np.fft.irfft",
            "np.gradient",
            "np.polyfit",
            "np.histogram",
            "np.percentile",
            "np.linalg.eig",
            "np.linalg.svd",
            "np.diff",
            "np.trapz",
        ],
        "out_of_scope": [
            "np.load",
            "np.save",
            "np.memmap",
            "np.ctypeslib",
            "np.frombuffer",
        ],
    }
    (OUT_DIR / "np_coverage.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(records)} golden cases for {len(implemented)} functions using NumPy {np.__version__}")


if __name__ == "__main__":
    main()
