use std::io::{self, BufRead, Write};

use serde::{Deserialize, Serialize};
use starlark::environment::Module;
use starlark::eval::Evaluator;
use starlark::syntax::AstModule;
use starlark::values::float::StarlarkFloat;
use starlark::values::tuple::TupleRef;
use starlark::values::{Value, ValueLike};
use tutorlang_starlark::{NdArrayVal, base_globals, tutor_dialect};

#[derive(Deserialize)]
struct Req {
    expr: String,
}

#[derive(Serialize)]
struct Resp {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn encode_f64(v: f64) -> serde_json::Value {
    if v.is_nan() {
        serde_json::Value::String("nan".to_owned())
    } else if v.is_infinite() {
        serde_json::Value::String(if v > 0.0 { "inf" } else { "-inf" }.to_owned())
    } else {
        serde_json::json!(v)
    }
}

fn encode_starlark(val: Value<'_>) -> Result<serde_json::Value, String> {
    if let Some(arr) = val.downcast_ref::<NdArrayVal>() {
        let data: Vec<serde_json::Value> = arr.data.iter().map(|&x| encode_f64(x)).collect();
        return Ok(serde_json::json!({
            "kind": "array",
            "shape": arr.data.shape(),
            "data": data,
        }));
    }
    if let Some(b) = val.unpack_bool() {
        return Ok(serde_json::json!({
            "kind": "scalar",
            "value": if b { 1.0 } else { 0.0 },
        }));
    }
    if let Some(i) = val.unpack_i32() {
        return Ok(serde_json::json!({
            "kind": "scalar",
            "value": f64::from(i),
        }));
    }
    if let Some(f) = val.downcast_ref::<StarlarkFloat>() {
        return Ok(serde_json::json!({
            "kind": "scalar",
            "value": encode_f64(f.0),
        }));
    }
    if let Some(tup) = TupleRef::from_value(val) {
        let items = tup
            .iter()
            .map(encode_starlark)
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(serde_json::json!({
            "kind": "tuple",
            "items": items,
        }));
    }
    Err(format!("unsupported Starlark type: {}", val.get_type()))
}

fn main() {
    let globals = base_globals();
    let dialect = tutor_dialect();
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Req>(trimmed) {
            Err(e) => Resp {
                ok: false,
                value: None,
                error: Some(format!("bad json: {e}")),
            },
            Ok(req) => match AstModule::parse("bridge.star", req.expr, &dialect) {
                Err(e) => Resp {
                    ok: false,
                    value: None,
                    error: Some(format!("parse error: {e}")),
                },
                Ok(ast) => Module::with_temp_heap(|module| {
                    let mut eval = Evaluator::new(&module);
                    match eval.eval_module(ast, &globals) {
                        Err(e) => Resp {
                            ok: false,
                            value: None,
                            error: Some(format!("eval error: {e}")),
                        },
                        Ok(val) => match encode_starlark(val) {
                            Ok(v) => Resp {
                                ok: true,
                                value: Some(v),
                                error: None,
                            },
                            Err(e) => Resp {
                                ok: false,
                                value: None,
                                error: Some(e),
                            },
                        },
                    }
                }),
            },
        };
        let out = serde_json::to_string(&resp).expect("serialize resp");
        let _ = writeln!(stdout, "{out}");
        let _ = stdout.flush();
    }
}
