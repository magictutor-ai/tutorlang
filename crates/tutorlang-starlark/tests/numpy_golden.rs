use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use starlark::environment::Module;
use starlark::eval::Evaluator;
use starlark::syntax::AstModule;
use starlark::values::float::StarlarkFloat;
use starlark::values::tuple::TupleRef;
use starlark::values::{Value, ValueLike};
use tutorlang_starlark::{NdArrayVal, base_globals, tutor_dialect};

#[derive(Debug, Deserialize)]
struct GoldenFile {
    numpy_version: String,
    cases: Vec<GoldenCase>,
}

#[derive(Debug, Deserialize)]
struct GoldenCase {
    #[serde(rename = "fn")]
    fn_name: String,
    category: String,
    expr: String,
    expect_error: bool,
    expected: Option<RawExpectedVal>,
}

#[derive(Debug, Deserialize)]
struct RawExpectedVal {
    kind: String,
    value: Option<f64>,
    special: Option<String>,
    shape: Option<Vec<usize>>,
    data: Option<Vec<serde_json::Value>>,
    items: Option<Vec<RawExpectedVal>>,
}

#[derive(Debug)]
enum ExpectedVal {
    Scalar {
        value: Option<f64>,
        special: Option<String>,
    },
    Array {
        shape: Vec<usize>,
        data: Vec<serde_json::Value>,
    },
    Tuple {
        items: Vec<ExpectedVal>,
    },
}

impl RawExpectedVal {
    fn into_expected(self) -> ExpectedVal {
        match self.kind.as_str() {
            "scalar" => ExpectedVal::Scalar {
                value: self.value,
                special: self.special,
            },
            "array" => ExpectedVal::Array {
                shape: self.shape.unwrap_or_default(),
                data: self.data.unwrap_or_default(),
            },
            "tuple" => ExpectedVal::Tuple {
                items: self
                    .items
                    .unwrap_or_default()
                    .into_iter()
                    .map(RawExpectedVal::into_expected)
                    .collect(),
            },
            other => panic!("unknown expected kind: {other}"),
        }
    }
}

fn load_golden() -> GoldenFile {
    let raw = include_str!("fixtures/numpy_golden.json");
    serde_json::from_str(raw).expect("parse fixtures/numpy_golden.json")
}

fn eval_expr_to_json(expr: &str) -> Result<ExpectedVal, String> {
    let globals = base_globals();
    let ast = AstModule::parse("golden.star", expr.to_owned(), &tutor_dialect())
        .map_err(|e| format!("parse error: {e}"))?;
    Module::with_temp_heap(|module| {
        let mut eval = Evaluator::new(&module);
        let val = eval
            .eval_module(ast, &globals)
            .map_err(|e| format!("eval error: {e}"))?;
        starlark_to_expected(val)
    })
}

fn encode_f64_scalar(v: f64) -> ExpectedVal {
    if v.is_nan() {
        ExpectedVal::Scalar {
            value: None,
            special: Some("nan".to_owned()),
        }
    } else if v.is_infinite() {
        ExpectedVal::Scalar {
            value: None,
            special: Some(if v > 0.0 { "inf" } else { "-inf" }.to_owned()),
        }
    } else {
        ExpectedVal::Scalar {
            value: Some(v),
            special: None,
        }
    }
}

fn starlark_to_expected(val: Value<'_>) -> Result<ExpectedVal, String> {
    if let Some(arr) = val.downcast_ref::<NdArrayVal>() {
        if arr.data.ndim() == 0 {
            return Ok(encode_f64_scalar(arr.data[ndarray::IxDyn(&[])]));
        }
        let data = arr
            .data
            .iter()
            .map(|&x| {
                if x.is_nan() {
                    serde_json::Value::String("nan".to_owned())
                } else if x.is_infinite() {
                    serde_json::Value::String(if x > 0.0 { "inf" } else { "-inf" }.to_owned())
                } else {
                    serde_json::json!(x)
                }
            })
            .collect();
        return Ok(ExpectedVal::Array {
            shape: arr.data.shape().to_vec(),
            data,
        });
    }
    if let Some(i) = val.unpack_i32() {
        return Ok(encode_f64_scalar(f64::from(i)));
    }
    if let Some(f) = val.downcast_ref::<StarlarkFloat>() {
        return Ok(encode_f64_scalar(f.0));
    }
    if let Some(tup) = TupleRef::from_value(val) {
        let items = tup
            .iter()
            .map(starlark_to_expected)
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(ExpectedVal::Tuple { items });
    }
    Err(format!(
        "unsupported Starlark return type: {}",
        val.get_type()
    ))
}

fn json_num_eq(got: &serde_json::Value, exp: &serde_json::Value) -> bool {
    match (got.as_str(), exp.as_str()) {
        (Some(a), Some(b)) => a == b,
        (None, None) => match (got.as_f64(), exp.as_f64()) {
            (Some(a), Some(b)) => (a - b).abs() <= 1e-10 + 1e-10 * b.abs(),
            _ => false,
        },
        _ => false,
    }
}

fn assert_expected_eq(got: &ExpectedVal, exp: &ExpectedVal, expr: &str) {
    match (got, exp) {
        (
            ExpectedVal::Scalar {
                value: gv,
                special: gs,
            },
            ExpectedVal::Scalar {
                value: ev,
                special: es,
            },
        ) => {
            if gs.is_some() || es.is_some() {
                assert_eq!(gs, es, "special mismatch for `{expr}`");
            } else {
                let g = gv.unwrap();
                let e = ev.unwrap();
                assert!(
                    (g - e).abs() <= 1e-10 + 1e-10 * e.abs(),
                    "scalar mismatch for `{expr}`: got {g}, expected {e}"
                );
            }
        }
        (
            ExpectedVal::Array {
                shape: gs,
                data: gd,
            },
            ExpectedVal::Array {
                shape: es,
                data: ed,
            },
        ) => {
            assert_eq!(gs, es, "shape mismatch for `{expr}`");
            assert_eq!(gd.len(), ed.len(), "len mismatch for `{expr}`");
            for (idx, (g, e)) in gd.iter().zip(ed.iter()).enumerate() {
                assert!(
                    json_num_eq(g, e),
                    "element[{idx}] mismatch for `{expr}`: got {g}, expected {e}"
                );
            }
        }
        (ExpectedVal::Tuple { items: gi }, ExpectedVal::Tuple { items: ei }) => {
            assert_eq!(gi.len(), ei.len(), "tuple len mismatch for `{expr}`");
            for (g, e) in gi.iter().zip(ei.iter()) {
                assert_expected_eq(g, e, expr);
            }
        }
        _ => panic!("kind mismatch for `{expr}`: got {got:?}, expected {exp:?}"),
    }
}

/// 门禁 1：运行时反射检查 `dir(np)` 与 `dir(np.linalg)` 的每一个导出函数
/// 在 `numpy_golden.json` 中都必须覆盖 `basic`、`shape`、`edge` 三类用例，零遗漏。
#[test]
fn reflection_gate_every_exported_np_function_is_tested() {
    let golden = load_golden();
    let mut covered: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for c in &golden.cases {
        covered
            .entry(c.fn_name.clone())
            .or_default()
            .insert(c.category.clone());
    }

    let globals = base_globals();
    let exported: Vec<String> = Module::with_temp_heap(|module| {
        let code = r#"
out = []
for name in dir(np):
    if name not in ["pi", "e", "inf", "nan", "linalg", "fft"]:
        out.append("np." + name)
for name in dir(np.linalg):
    out.append("np.linalg." + name)
for name in dir(np.fft):
    out.append("np.fft." + name)
out
"#;
        let ast = AstModule::parse("reflect.star", code.to_owned(), &tutor_dialect()).unwrap();
        let mut eval = Evaluator::new(&module);
        let val = eval.eval_module(ast, &globals).unwrap();
        let list = starlark::values::list::ListRef::from_value(val).unwrap();
        list.iter()
            .map(|v| v.unpack_str().unwrap().to_owned())
            .collect()
    });

    assert!(
        exported.len() >= 40,
        "expected >= 40 exported np functions, got {}",
        exported.len()
    );

    let mut missing = Vec::new();
    for fn_name in &exported {
        let cats = covered.get(fn_name);
        for req in ["basic", "shape", "edge"] {
            if !cats.is_some_and(|s| s.contains(req)) {
                missing.push(format!("{fn_name} missing `{req}`"));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "reflection coverage gate failed (add golden cases in gen_numpy_golden.py):\n{}",
        missing.join("\n")
    );
}

/// 门禁 2：全量真 NumPy 黄金差分测试（零 Python 运行时依赖）。
#[test]
fn matches_real_numpy_golden_fixtures() {
    let golden = load_golden();
    assert!(!golden.numpy_version.is_empty());
    assert!(golden.cases.len() >= 120);

    for case in golden.cases {
        let res = eval_expr_to_json(&case.expr);
        if case.expect_error {
            assert!(
                res.is_err(),
                "expected error for `{}` ({}), got {:?}",
                case.expr,
                case.fn_name,
                res
            );
        } else {
            let got = res.unwrap_or_else(|e| {
                panic!(
                    "unexpected error for `{}` ({}): {e}",
                    case.expr, case.fn_name
                )
            });
            let exp = case
                .expected
                .expect("missing expected value")
                .into_expected();
            assert_expected_eq(&got, &exp, &case.expr);
        }
    }
}

/// 门禁 3：验证 `NdArray` 向量化算术运算符、切片索引、属性与矩阵不变量。
#[test]
fn ndarray_operators_indexing_and_invariants_match_numpy() {
    let globals = base_globals();
    let script = r#"
a = np.array([[1.0, 2.0], [3.0, 4.0]])
b = np.array([10.0, 20.0])
c = a + b
assert_ok = (
    a.shape == (2, 2)
    and a.ndim == 2
    and a.size == 4
    and c[(0, 0)] == 11.0
    and c[1][1] == 24.0
    and (a * 2.0)[(1, 0)] == 6.0
    and (2.0 * a)[1][0] == 6.0
    and (-a)[(0, 1)] == -2.0
    and a.T[(0, 1)] == 3.0
    and a.reshape((4,)).size == 4
)
inv_a = np.linalg.inv(a)
eye_err = np.max(np.abs(np.matmul(a, inv_a) - np.eye(2)))
assert_ok and eye_err < 1e-12
"#;
    let ast = AstModule::parse("ops.star", script.to_owned(), &tutor_dialect()).unwrap();
    let ok = Module::with_temp_heap(|module| {
        let mut eval = Evaluator::new(&module);
        eval.eval_module(ast, &globals)
            .unwrap()
            .unpack_bool()
            .unwrap()
    });
    assert!(ok);
}

/// 门禁 3b：方案 A 零形变语法回归门禁（`1-a`, `1/a`, `**`, `@`, `a[i,j]`, 多维切片, `a > 0`, `a[a > 0]`）。
#[test]
fn plan_a_syntax_parity_zero_distortion_gate() {
    let globals = base_globals();
    let script = r#"
a = np.array([1.0, 2.0, 4.0])
m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
A = np.array([[1.0, 2.0], [3.0, 4.0]])
B = np.array([[5.0, 6.0], [7.0, 8.0]])
v = np.array([-2.0, 0.0, 3.0, 5.0])

ok = (
    # 标量左减/左除
    (10.0 - a)[0] == 9.0
    and (8.0 / a)[2] == 2.0
    # 幂运算符（含 Python 优先级与右结合：-2**2 == -4, 2**3**2 == 512）
    and (-2 ** 2) == -4.0
    and (2 ** 3 ** 2) == 512.0
    and (a ** 2)[1] == 4.0
    and (2.0 ** a)[2] == 16.0
    # 矩阵乘 @
    and (A @ B)[0, 0] == 19.0
    and (A @ B)[1, 1] == 50.0
    # 逗号下标 + 1D/反转/2D 切片
    and m[1, 2] == 6.0
    and a[1:3].tolist() == [2.0, 4.0]
    and a[::-1].tolist() == [4.0, 2.0, 1.0]
    and m[:, 1].tolist() == [2.0, 5.0, 8.0]
    and m[0:3:2, 1:].tolist() == [[2.0, 3.0], [8.0, 9.0]]
    # 数组比较 + 反射比较 + 布尔掩码 + np.where
    and (v > 0).tolist() == [0.0, 0.0, 1.0, 1.0]
    and (0 < v).tolist() == [0.0, 0.0, 1.0, 1.0]
    and v[v > 0].tolist() == [3.0, 5.0]
    and np.where(v > 0, v, -v).tolist() == [2.0, 0.0, 3.0, 5.0]
)
ok
"#;
    let ast = AstModule::parse("parity.star", script.to_owned(), &tutor_dialect()).unwrap();
    let ok = Module::with_temp_heap(|module| {
        let mut eval = Evaluator::new(&module);
        eval.eval_module(ast, &globals)
            .unwrap()
            .unpack_bool()
            .unwrap()
    });
    assert!(ok, "Plan A syntax parity gate failed");
}

/// 门禁 4（轨 2）：单进程 Live Python NumPy 随机差分模糊测试（520 组随机 shape/广播/线代/边界）。
/// 默认 `#[ignore]` 保持 `cargo test` 零 Python 依赖与 0.05s 速度；
/// 运行：`cargo test -p tutorlang-starlark --test numpy_golden -- --ignored --nocapture`
#[test]
#[ignore = "requires local python3 + numpy; run with --ignored"]
fn live_numpy_differential_fuzz() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let py_script = r#"
import json, math, random
import numpy as np

rng = random.Random(20261126)

def fmt_num(x):
    if math.isnan(x): return "np.nan"
    if math.isinf(x): return "np.inf" if x > 0 else "-np.inf"
    return repr(round(x, 4))

def fmt_nested(arr):
    if isinstance(arr, list):
        return "[" + ", ".join(fmt_nested(v) for v in arr) + "]"
    return fmt_num(arr)

def rand_nested(shape, lo=-5.0, hi=5.0, allow_special=False):
    if len(shape) == 0:
        if allow_special and rng.random() < 0.08:
            return rng.choice([float("nan"), float("inf"), float("-inf"), 0.0, -0.0])
        return rng.uniform(lo, hi)
    return [rand_nested(shape[1:], lo, hi, allow_special) for _ in range(shape[0])]

exprs = []

unary_specs = [
    ("np.sin", -10, 10, True), ("np.cos", -10, 10, True), ("np.tan", -1.4, 1.4, False),
    ("np.arcsin", -0.99, 0.99, False), ("np.arccos", -0.99, 0.99, False), ("np.arctan", -20, 20, True),
    ("np.sinh", -4, 4, False), ("np.cosh", -4, 4, False), ("np.tanh", -8, 8, True),
    ("np.exp", -6, 6, False), ("np.log", 0.01, 50, False), ("np.log10", 0.01, 50, False),
    ("np.sqrt", 0.0, 50, False), ("np.abs", -10, 10, True),
    ("np.floor", -10, 10, False), ("np.ceil", -10, 10, False),
    ("np.round", -10, 10, False), ("np.sign", -10, 10, True),
]
shapes = [(1,), (4,), (2, 3), (3, 1), (2, 2, 2), (0,)]
for fn, lo, hi, sp in unary_specs:
    for _ in range(12):
        sh = rng.choice(shapes)
        a = rand_nested(sh, lo, hi, sp)
        exprs.append(f"{fn}({fmt_nested(a)})")

bcast_pairs = [
    ((3,), (3,)), ((2, 3), (3,)), ((2, 1), (1, 4)),
    ((2, 1, 3), (1, 4, 3)), ((3, 2), (1,)), ((2, 3), (2, 3)),
]
for _ in range(100):
    sa, sb = rng.choice(bcast_pairs)
    a = fmt_nested(rand_nested(sa, -5, 5))
    b = fmt_nested(rand_nested(sb, 0.2, 5))
    op = rng.choice(["+", "-", "*", "/", "np.arctan2", "np.hypot", "np.maximum", "np.minimum", "np.power"])
    if op == "np.power":
        a = fmt_nested(rand_nested(sa, 0.1, 4))
        b = fmt_nested(rand_nested(sb, -2, 3))
    if op.startswith("np."):
        exprs.append(f"{op}({a}, {b})")
    else:
        exprs.append(f"np.array({a}) {op} np.array({b})")

for _ in range(110):
    sh = rng.choice([(5,), (2, 4), (3, 2, 2)])
    a = fmt_nested(rand_nested(sh, -8, 8))
    ax = rng.choice([None, 0, len(sh) - 1, -1])
    fn = rng.choice(["np.sum", "np.prod", "np.mean", "np.std", "np.var", "np.min", "np.max", "np.argmin", "np.argmax", "np.cumsum"])
    if ax is None:
        exprs.append(f"{fn}({a})")
    else:
        exprs.append(f"{fn}({a}, axis={ax})")

for _ in range(60):
    a = fmt_nested(rand_nested((2, 3), -5, 5))
    b = fmt_nested(rand_nested((2, 3), -5, 5))
    c = fmt_nested(rand_nested((2, 3), -1, 1))
    choice = rng.randrange(6)
    if choice == 0:
        exprs.append(f"np.where({c}, {a}, {b})")
    elif choice == 1:
        exprs.append(f"np.clip({a}, -1.5, 2.5)")
    elif choice == 2:
        exprs.append(f"np.concatenate(({a}, {b}), axis={rng.choice([0, 1, -1])})")
    elif choice == 3:
        exprs.append(f"np.stack(({a}, {b}), axis={rng.choice([0, 1, 2])})")
    elif choice == 4:
        exprs.append(f"np.reshape({a}, {rng.choice(['(3, 2)', '(6,)', '(-1, 2)', '(3, -1)'])})")
    else:
        exprs.append(f"np.transpose({a})")

for _ in range(70):
    n = rng.choice([2, 3, 4, 5])
    m = [[rng.uniform(-2, 2) + (6.0 if i == j else 0.0) for j in range(n)] for i in range(n)]
    v = [rng.uniform(-3, 3) for _ in range(n)]
    ms, vs = fmt_nested(m), fmt_nested(v)
    kind = rng.randrange(6)
    if kind == 0:
        exprs.append(f"np.linalg.det({ms})")
    elif kind == 1:
        exprs.append(f"np.linalg.inv({ms})")
    elif kind == 2:
        exprs.append(f"np.linalg.solve({ms}, {vs})")
    elif kind == 3:
        exprs.append(f"np.linalg.norm({vs})")
    elif kind == 4:
        exprs.append(f"np.matmul({ms}, {vs})")
    else:
        exprs.append(f"np.dot({vs}, {vs})")

def encode(v):
    if isinstance(v, (bool, np.bool_)):
        return {"kind": "scalar", "value": 1.0 if bool(v) else 0.0}
    if isinstance(v, (int, np.integer)):
        return {"kind": "scalar", "value": float(int(v))}
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if math.isnan(fv): return {"kind": "scalar", "special": "nan"}
        if math.isinf(fv): return {"kind": "scalar", "special": "inf" if fv > 0 else "-inf"}
        return {"kind": "scalar", "value": fv}
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim == 0:
        return encode(float(arr.item()))
    flat = []
    for x in arr.ravel().tolist():
        if math.isnan(x): flat.append("nan")
        elif math.isinf(x): flat.append("inf" if x > 0 else "-inf")
        else: flat.append(x)
    return {"kind": "array", "shape": list(arr.shape), "data": flat}

out = []
for e in exprs:
    val = eval(e, {"__builtins__": {}}, {"np": np})
    out.append({"expr": e, "expected": encode(val)})

print(json.dumps(out))
"#;

    let mut child = Command::new("python3")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn python3");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(py_script.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("python3 output");
    assert!(output.status.success(), "python3 fuzz generator failed");

    #[derive(Deserialize)]
    struct FuzzCase {
        expr: String,
        expected: RawExpectedVal,
    }

    let cases: Vec<FuzzCase> =
        serde_json::from_slice(&output.stdout).expect("parse fuzz cases json");
    let total = cases.len();
    assert!(total >= 500, "expected >= 500 fuzz cases, got {total}");

    let mut failures = Vec::new();
    for (idx, case) in cases.into_iter().enumerate() {
        let exp = case.expected.into_expected();
        match eval_expr_to_json(&case.expr) {
            Err(e) => failures.push(format!("#{idx} EVAL ERR `{}`: {e}", case.expr)),
            Ok(got) => {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    assert_expected_eq(&got, &exp, &case.expr);
                }));
                if let Err(payload) = res {
                    let msg = payload
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| payload.downcast_ref::<&str>().copied())
                        .unwrap_or("mismatch");
                    failures.push(format!("#{idx} {msg}"));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Live NumPy differential fuzz found {} mismatches (showing first 10):\n{}",
        failures.len(),
        failures
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    eprintln!("Live NumPy differential fuzz: {total}/{total} random cases matched real NumPy!");
}
