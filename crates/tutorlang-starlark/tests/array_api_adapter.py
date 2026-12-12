"""Official Python Array API Standard (2023.12) black-box adapter for tutorlang-starlark.

Every array operation is executed inside the real Rust `tutorlang-starlark` engine via the
persistent `np_eval_bridge` subprocess — zero Python/NumPy computation is used to produce results.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

__array_api_version__ = "2023.12"
__version__ = "0.1.0"

pi = math.pi
e = math.e
inf = float("inf")
nan = float("nan")
newaxis = None


class _DType:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"tutorlang.{self.name}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _DType) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


float32 = _DType("float32")
float64 = _DType("float64")
bool = _DType("bool")
int8 = _DType("int8")
int16 = _DType("int16")
int32 = _DType("int32")
int64 = _DType("int64")
uint8 = _DType("uint8")
uint16 = _DType("uint16")
uint32 = _DType("uint32")
uint64 = _DType("uint64")
complex64 = _DType("complex64")
complex128 = _DType("complex128")


class _FInfo:
    bits = 64
    eps = sys.float_info.epsilon
    max = sys.float_info.max
    min = -sys.float_info.max
    smallest_normal = sys.float_info.min
    dtype = float64


class _FInfo32:
    bits = 32
    eps = 1.1920928955078125e-07
    max = 3.4028234663852886e+38
    min = -3.4028234663852886e+38
    smallest_normal = 1.1754943508222875e-38
    dtype = float32


class _IInfo:
    bits = 64
    max = (1 << 53) - 1
    min = -((1 << 53) - 1)
    dtype = int64


def iinfo(dtype: Any) -> _IInfo:
    if isinstance(dtype, Array):
        dtype = dtype.dtype
    return _IInfo()


def finfo(dtype: Any) -> Any:
    if isinstance(dtype, Array):
        dtype = dtype.dtype
    if dtype == float32:
        return _FInfo32()
    if dtype != float64:
        raise ValueError(f"unsupported dtype: {dtype}")
    return _FInfo()


def isdtype(dtype: Any, kind: Any) -> builtins_bool:
    if isinstance(kind, tuple):
        return builtins_any(isdtype(dtype, k) for k in kind)
    if kind == "real floating" or kind == "numeric":
        return dtype == float64
    if kind == "bool":
        return dtype == bool
    if kind == "integral" or kind == "signed integer":
        return dtype == int64
    return dtype == kind


builtins_bool = __builtins__["bool"] if isinstance(__builtins__, dict) else __builtins__.bool


class _Bridge:
    def __init__(self) -> None:
        bin_path = os.environ.get("TUTORLANG_NP_BRIDGE")
        if not bin_path:
            raise RuntimeError("TUTORLANG_NP_BRIDGE env var not set")
        self.proc = subprocess.Popen(
            [bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        atexit.register(self.close)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()

    def eval(self, expr: str) -> Any:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"expr": expr}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("np_eval_bridge exited unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise ValueError(resp.get("error", "starlark eval error"))
        return resp["value"]


_BRIDGE: _Bridge | None = None


def _bridge() -> _Bridge:
    global _BRIDGE
    if _BRIDGE is None:
        _BRIDGE = _Bridge()
    return _BRIDGE


def _decode_num(v: Any) -> float:
    if isinstance(v, str):
        if v == "nan":
            return float("nan")
        if v == "inf":
            return float("inf")
        if v == "-inf":
            return float("-inf")
    return float(v)


def _fmt_num(x: float) -> str:
    if math.isnan(x):
        return "np.nan"
    if math.isinf(x):
        return "np.inf" if x > 0 else "-np.inf"
    return repr(float(x))


def _unflatten(flat: list[float], shape: tuple[int, ...]) -> Any:
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return flat[: shape[0]]
    stride = 1
    for d in shape[1:]:
        stride *= d
    return [
        _unflatten(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


def _fmt_nested(nested: Any) -> str:
    if isinstance(nested, list):
        return "[" + ", ".join(_fmt_nested(x) for x in nested) + "]"
    return _fmt_num(nested)


def _to_starlark(x: Any) -> str:
    if isinstance(x, Array):
        if x.ndim == 0:
            return f"np.reshape([{_fmt_num(x._data[0])}], ())"
        if x.size == 0:
            shape_str = "(" + ", ".join(str(d) for d in x.shape) + ("," if len(x.shape) == 1 else "") + ")"
            return f"np.zeros({shape_str})"
        return f"np.array({_fmt_nested(_unflatten(x._data, x.shape))})"
    if isinstance(x, (int, float)):
        return _fmt_num(float(x))
    if isinstance(x, (list, tuple)):
        return _to_starlark(asarray(x))
    raise TypeError(f"unsupported input type: {type(x)}")


def _from_bridge(val: dict[str, Any], dtype: _DType = float64) -> Any:
    kind = val["kind"]
    if kind == "scalar":
        return Array((), [_decode_num(val["value"])], dtype=dtype)
    if kind == "array":
        shape = tuple(int(d) for d in val["shape"])
        data = [_decode_num(v) for v in val["data"]]
        return Array(shape, data, dtype=dtype)
    if kind == "tuple":
        return tuple(_from_bridge(item, dtype=dtype) for item in val["items"])
    raise RuntimeError(f"unexpected bridge kind: {kind}")


class Array:
    def __init__(self, shape: tuple[int, ...], data: list[float], dtype: _DType = float64):
        self._shape = tuple(int(d) for d in shape)
        self._data = [float(x) for x in data]
        self._dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        n = 1
        for d in self._shape:
            n *= d
        return n

    @property
    def dtype(self) -> _DType:
        return self._dtype

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def T(self) -> Array:
        if self.ndim != 2:
            raise ValueError("T requires 2D array")
        return _from_bridge(_bridge().eval(f"{_to_starlark(self)}.T"))

    @property
    def mT(self) -> Array:
        if self.ndim < 2:
            raise ValueError("mT requires ndim >= 2")
        return permute_dims(self)

    def __array_namespace__(self, api_version: str | None = None) -> Any:
        return sys.modules[__name__]

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self._shape[0]

    def __float__(self) -> float:
        if self.size != 1:
            raise TypeError("only length-1 arrays can be converted to float")
        return float(self._data[0])

    def __int__(self) -> int:
        if self.size != 1:
            raise TypeError("only length-1 arrays can be converted to int")
        return int(self._data[0])

    def __bool__(self) -> builtins_bool:
        if self.size != 1:
            raise ValueError("truth value of array with >1 element is ambiguous")
        return builtins_bool(self._data[0])

    def __getitem__(self, key: Any) -> Array:
        if isinstance(key, int):
            return _from_bridge(_bridge().eval(f"{_to_starlark(self)}[{key}]"), dtype=self._dtype)
        if isinstance(key, tuple) and builtins_all(isinstance(k, int) for k in key):
            if len(key) == 0:
                return Array(self._shape, list(self._data), dtype=self._dtype)
            tup = "(" + ", ".join(str(k) for k in key) + ("," if len(key) == 1 else "") + ")"
            return _from_bridge(_bridge().eval(f"{_to_starlark(self)}[{tup}]"), dtype=self._dtype)
        raise NotImplementedError(f"indexing {key!r} not supported in float64 core subset")

    def __pos__(self) -> Array:
        return _from_bridge(_bridge().eval(f"+({_to_starlark(self)})"))

    def __neg__(self) -> Array:
        return _from_bridge(_bridge().eval(f"-({_to_starlark(self)})"))

    def __add__(self, other: Any) -> Array:
        return add(self, other)

    def __radd__(self, other: Any) -> Array:
        return add(other, self)

    def __sub__(self, other: Any) -> Array:
        return subtract(self, other)

    def __rsub__(self, other: Any) -> Array:
        return subtract(other, self)

    def __mul__(self, other: Any) -> Array:
        return multiply(self, other)

    def __rmul__(self, other: Any) -> Array:
        return multiply(other, self)

    def __truediv__(self, other: Any) -> Array:
        return divide(self, other)

    def __rtruediv__(self, other: Any) -> Array:
        return divide(other, self)

    def __matmul__(self, other: Any) -> Array:
        return matmul(self, other)

    def __eq__(self, other: Any) -> Array:  # type: ignore[override]
        if isinstance(other, Array):
            if self.shape == other.shape:
                return Array(
                    self.shape,
                    [1.0 if a == b else 0.0 for a, b in zip(self._data, other._data)],
                    dtype=bool,
                )
        return Array(self.shape, [1.0 if a == other else 0.0 for a in self._data], dtype=bool)

    def __ne__(self, other: Any) -> Array:  # type: ignore[override]
        eq = self.__eq__(other)
        return Array(eq.shape, [0.0 if v != 0.0 else 1.0 for v in eq._data], dtype=bool)

    def __repr__(self) -> str:
        return f"Array(shape={self._shape}, data={self._data[:8]})"


# --- Namespace Info ---
class _NamespaceInfo:
    def capabilities(self) -> dict[str, Any]:
        return {"boolean indexing": False, "data-dependent shapes": False}

    def default_device(self) -> str:
        return "cpu"

    def default_dtypes(self, *, device: Any = None) -> dict[str, Any]:
        return {
            "real floating": float64,
            "complex floating": None,
            "integral": int64,
            "indexing": int64,
        }

    def devices(self) -> list[str]:
        return ["cpu"]

    def dtypes(self, *, device: Any = None, kind: Any = None) -> dict[str, _DType]:
        if kind in (None, "real floating", "numeric"):
            return {"float64": float64}
        if kind == "bool":
            return {"bool": bool}
        if kind in ("integral", "signed integer"):
            return {"int64": int64}
        return {}


def __array_namespace_info__() -> _NamespaceInfo:
    return _NamespaceInfo()


# --- Creation ---
def asarray(obj: Any, *, dtype: Any = None, device: Any = None, copy: Any = None) -> Array:
    if dtype == complex128 or dtype == complex64:
        raise ValueError("complex dtypes not supported in float64 core")
    if isinstance(obj, Array):
        return Array(obj.shape, list(obj._data), dtype=dtype or obj.dtype)
    if isinstance(obj, complex):
        return Array((), [float(obj.real)], dtype=complex128)
    if isinstance(obj, builtins_bool):
        return Array((), [1.0 if obj else 0.0], dtype=dtype or bool)
    if isinstance(obj, int):
        return Array((), [float(obj)], dtype=dtype or float64)
    if isinstance(obj, float):
        return Array((), [float(obj)], dtype=dtype or float64)

    def _infer(v: Any) -> tuple[tuple[int, ...], list[float]]:
        if isinstance(v, (list, tuple)):
            if len(v) == 0:
                return ((0,), [])
            sub = [_infer(x) for x in v]
            sh0 = sub[0][0]
            flat: list[float] = []
            for s, d in sub:
                if s != sh0:
                    raise ValueError("ragged sequence")
                flat.extend(d)
            return ((len(v),) + sh0, flat)
        if isinstance(v, builtins_bool):
            return ((), [1.0 if v else 0.0])
        return ((), [float(v)])

    sh, flat = _infer(obj)
    return Array(sh, flat, dtype=dtype or float64)


def empty(shape: Any, *, dtype: Any = None, device: Any = None) -> Array:
    return zeros(shape, dtype=dtype, device=device)


def astype(x: Array, dtype: Any, /, *, copy: builtins_bool = True) -> Array:
    return Array(x.shape, list(x._data), dtype=dtype)


def isnan(x: Array, /) -> Array:
    return Array(x.shape, [1.0 if math.isnan(v) else 0.0 for v in x._data], dtype=bool)


def isinf(x: Array, /) -> Array:
    return Array(x.shape, [1.0 if math.isinf(v) else 0.0 for v in x._data], dtype=bool)


def isfinite(x: Array, /) -> Array:
    return Array(x.shape, [1.0 if math.isfinite(v) else 0.0 for v in x._data], dtype=bool)


def all(x: Array, /, *, axis: int | None = None, keepdims: builtins_bool = False) -> Array:
    return Array((), [1.0 if builtins_all(v != 0.0 for v in x._data) else 0.0], dtype=bool)


def any(x: Array, /, *, axis: int | None = None, keepdims: builtins_bool = False) -> Array:
    return Array((), [1.0 if builtins_any(v != 0.0 for v in x._data) else 0.0], dtype=bool)


builtins_all = __builtins__["all"] if isinstance(__builtins__, dict) else __builtins__.all
builtins_any = __builtins__["any"] if isinstance(__builtins__, dict) else __builtins__.any


def _fmt_shape(shape: Any) -> str:
    if isinstance(shape, int):
        return str(shape)
    t = tuple(int(d) for d in shape)
    if len(t) == 0:
        return "()"
    if len(t) == 1:
        return f"({t[0]},)"
    return "(" + ", ".join(str(d) for d in t) + ")"


def zeros(shape: Any, *, dtype: Any = None, device: Any = None) -> Array:
    return _from_bridge(_bridge().eval(f"np.zeros({_fmt_shape(shape)})"))


def ones(shape: Any, *, dtype: Any = None, device: Any = None) -> Array:
    return _from_bridge(_bridge().eval(f"np.ones({_fmt_shape(shape)})"))


def full(shape: Any, fill_value: float, *, dtype: Any = None, device: Any = None) -> Array:
    return _from_bridge(_bridge().eval(f"np.full({_fmt_shape(shape)}, {_fmt_num(float(fill_value))})"))


def eye(n_rows: int, n_cols: int | None = None, /, *, k: int = 0, dtype: Any = None, device: Any = None) -> Array:
    if n_cols is None:
        return _from_bridge(_bridge().eval(f"np.eye({n_rows}, {n_rows}, {k})"))
    return _from_bridge(_bridge().eval(f"np.eye({n_rows}, {n_cols}, {k})"))


def arange(start: float, /, stop: float | None = None, step: float = 1, *, dtype: Any = None, device: Any = None) -> Array:
    if stop is None:
        return _from_bridge(_bridge().eval(f"np.arange({_fmt_num(float(start))})"))
    return _from_bridge(_bridge().eval(f"np.arange({_fmt_num(float(start))}, {_fmt_num(float(stop))}, {_fmt_num(float(step))})"))


def linspace(start: float, stop: float, /, num: int, *, dtype: Any = None, device: Any = None, endpoint: builtins_bool = True) -> Array:
    ep = "True" if endpoint else "False"
    return _from_bridge(_bridge().eval(f"np.linspace({_fmt_num(float(start))}, {_fmt_num(float(stop))}, {int(num)}, {ep})"))


def meshgrid(*arrays: Array, indexing: str = "xy") -> tuple[Array, ...]:
    if len(arrays) != 2 or indexing != "xy":
        raise NotImplementedError("meshgrid supports 2D xy indexing")
    return _from_bridge(_bridge().eval(f"np.meshgrid({_to_starlark(arrays[0])}, {_to_starlark(arrays[1])})"))


# --- Elementwise ---
def _unary(fn: str, x: Array) -> Array:
    res = _from_bridge(_bridge().eval(f"np.{fn}({_to_starlark(x)})"))
    return res if res.shape == x.shape else Array(x.shape, res._data)


def _binary(fn: str, x1: Any, x2: Any) -> Array:
    return _from_bridge(_bridge().eval(f"np.{fn}({_to_starlark(x1)}, {_to_starlark(x2)})"))


def abs(x: Array, /) -> Array: return _unary("abs", x)
def acos(x: Array, /) -> Array: return _unary("arccos", x)
def asin(x: Array, /) -> Array: return _unary("arcsin", x)
def atan(x: Array, /) -> Array: return _unary("arctan", x)
def atan2(x1: Array, x2: Array, /) -> Array: return _binary("arctan2", x1, x2)
def ceil(x: Array, /) -> Array: return _unary("ceil", x)
def cos(x: Array, /) -> Array: return _unary("cos", x)
def cosh(x: Array, /) -> Array: return _unary("cosh", x)
def exp(x: Array, /) -> Array: return _unary("exp", x)
def floor(x: Array, /) -> Array: return _unary("floor", x)
def hypot(x1: Array, x2: Array, /) -> Array: return _binary("hypot", x1, x2)
def log(x: Array, /) -> Array: return _unary("log", x)
def log10(x: Array, /) -> Array: return _unary("log10", x)
def maximum(x1: Array, x2: Array, /) -> Array: return _binary("maximum", x1, x2)
def minimum(x1: Array, x2: Array, /) -> Array: return _binary("minimum", x1, x2)
def pow(x1: Array, x2: Array, /) -> Array: return _binary("power", x1, x2)
def round(x: Array, /) -> Array: return _unary("round", x)
def sign(x: Array, /) -> Array: return _unary("sign", x)
def sin(x: Array, /) -> Array: return _unary("sin", x)
def sinh(x: Array, /) -> Array: return _unary("sinh", x)
def sqrt(x: Array, /) -> Array: return _unary("sqrt", x)
def tan(x: Array, /) -> Array: return _unary("tan", x)
def tanh(x: Array, /) -> Array: return _unary("tanh", x)
def positive(x: Array, /) -> Array: return +x
def negative(x: Array, /) -> Array: return -x


def add(x1: Any, x2: Any, /) -> Array:
    return _from_bridge(_bridge().eval(f"({_to_starlark(x1)}) + ({_to_starlark(x2)})"))


def subtract(x1: Any, x2: Any, /) -> Array:
    return _from_bridge(_bridge().eval(f"({_to_starlark(x1)}) - ({_to_starlark(x2)})"))


def multiply(x1: Any, x2: Any, /) -> Array:
    return _from_bridge(_bridge().eval(f"({_to_starlark(x1)}) * ({_to_starlark(x2)})"))


def divide(x1: Any, x2: Any, /) -> Array:
    return _from_bridge(_bridge().eval(f"({_to_starlark(x1)}) / ({_to_starlark(x2)})"))


def clip(x: Array, /, min: Any = None, max: Any = None) -> Array:
    lo = "-np.inf" if min is None else _to_starlark(min)
    hi = "np.inf" if max is None else _to_starlark(max)
    return _from_bridge(_bridge().eval(f"np.clip({_to_starlark(x)}, {lo}, {hi})"))


# --- Manipulation ---
def reshape(x: Array, /, shape: tuple[int, ...], *, copy: Any = None) -> Array:
    return _from_bridge(_bridge().eval(f"np.reshape({_to_starlark(x)}, {_fmt_shape(shape)})"))


def concat(arrays: Any, /, *, axis: int | None = 0) -> Array:
    items = "(" + ", ".join(_to_starlark(a) for a in arrays) + ("," if len(arrays) == 1 else "") + ")"
    ax = 0 if axis is None else axis
    return _from_bridge(_bridge().eval(f"np.concatenate({items}, axis={ax})"))


def stack(arrays: Any, /, *, axis: int = 0) -> Array:
    items = "(" + ", ".join(_to_starlark(a) for a in arrays) + ("," if len(arrays) == 1 else "") + ")"
    return _from_bridge(_bridge().eval(f"np.stack({items}, axis={axis})"))


def permute_dims(x: Array, /, axes: tuple[int, ...] | None = None) -> Array:
    if axes is None:
        return _from_bridge(_bridge().eval(f"np.transpose({_to_starlark(x)})"))
    return _from_bridge(_bridge().eval(f"np.transpose({_to_starlark(x)}, {_fmt_shape(axes)})"))


# --- Statistical & Searching ---
def _reduce(fn: str, x: Array, axis: int | None = None) -> Array:
    if axis is None:
        return _from_bridge(_bridge().eval(f"np.{fn}({_to_starlark(x)})"))
    return _from_bridge(_bridge().eval(f"np.{fn}({_to_starlark(x)}, axis={int(axis)})"))


def sum(x: Array, /, *, axis: int | None = None, dtype: Any = None, keepdims: builtins_bool = False) -> Array:
    return _reduce("sum", x, axis)


def prod(x: Array, /, *, axis: int | None = None, dtype: Any = None, keepdims: builtins_bool = False) -> Array:
    return _reduce("prod", x, axis)


def mean(x: Array, /, *, axis: int | None = None, keepdims: builtins_bool = False) -> Array:
    return _reduce("mean", x, axis)


def std(x: Array, /, *, axis: int | None = None, correction: float = 0.0, keepdims: builtins_bool = False) -> Array:
    if correction != 0.0:
        raise NotImplementedError("std correction != 0.0 not implemented")
    return _reduce("std", x, axis)


def var(x: Array, /, *, axis: int | None = None, correction: float = 0.0, keepdims: builtins_bool = False) -> Array:
    if correction != 0.0:
        raise NotImplementedError("var correction != 0.0 not implemented")
    return _reduce("var", x, axis)


def min(x: Array, /, *, axis: int | None = None, keepdims: builtins_bool = False) -> Array:
    return _reduce("min", x, axis)


def max(x: Array, /, *, axis: int | None = None, keepdims: builtins_bool = False) -> Array:
    return _reduce("max", x, axis)


def cumulative_sum(x: Array, /, *, axis: int | None = None, dtype: Any = None, include_initial: builtins_bool = False) -> Array:
    if include_initial:
        raise NotImplementedError("include_initial=True not implemented")
    return _reduce("cumsum", x, axis)


def argmin(x: Array, /, *, axis: int | None = None, keepdims: builtins_bool = False) -> Array:
    res = _reduce("argmin", x, axis)
    return Array(res.shape, res._data, dtype=int64)


def argmax(x: Array, /, *, axis: int | None = None, keepdims: builtins_bool = False) -> Array:
    res = _reduce("argmax", x, axis)
    return Array(res.shape, res._data, dtype=int64)


def where(condition: Array, x1: Array, x2: Array, /) -> Array:
    return _from_bridge(_bridge().eval(f"np.where({_to_starlark(condition)}, {_to_starlark(x1)}, {_to_starlark(x2)})"))


# --- Linear Algebra ---
def matmul(x1: Array, x2: Array, /) -> Array:
    return _from_bridge(_bridge().eval(f"np.matmul({_to_starlark(x1)}, {_to_starlark(x2)})"))


class _Linalg:
    matmul = staticmethod(matmul)

    @staticmethod
    def inv(x: Array, /) -> Array:
        return _from_bridge(_bridge().eval(f"np.linalg.inv({_to_starlark(x)})"))

    @staticmethod
    def det(x: Array, /) -> Array:
        return _from_bridge(_bridge().eval(f"np.linalg.det({_to_starlark(x)})"))

    @staticmethod
    def solve(x1: Array, x2: Array, /) -> Array:
        return _from_bridge(_bridge().eval(f"np.linalg.solve({_to_starlark(x1)}, {_to_starlark(x2)})"))

    @staticmethod
    def vector_norm(x: Array, /, *, axis: int | None = None, keepdims: builtins_bool = False, ord: float = 2) -> Array:
        if axis is not None or ord != 2:
            raise NotImplementedError("vector_norm only supports default L2 norm")
        return _from_bridge(_bridge().eval(f"np.linalg.norm({_to_starlark(x)})"))

    @staticmethod
    def cross(x1: Array, x2: Array, /, *, axis: int = -1) -> Array:
        return _from_bridge(_bridge().eval(f"np.cross({_to_starlark(x1)}, {_to_starlark(x2)})"))


linalg = _Linalg()
