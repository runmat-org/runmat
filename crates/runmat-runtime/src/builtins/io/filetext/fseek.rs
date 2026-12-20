//! Move the cursor of a session-owned file and reset EOF only on success.
use super::{cooperation, helpers, registry};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericDType, Value};
use std::io::{Seek, SeekFrom};

fn invalid(message: &str) -> RuntimeError {
    build_runtime_error(format!("fseek: {message}"))
        .with_builtin("fseek")
        .with_identifier("RunMat:fseek:InvalidInput")
        .build()
}

pub(super) fn integer(value: &Value) -> BuiltinResult<i64> {
    let n = match value {
        Value::Num(x) => *x,
        Value::Tensor(t) if t.len() == 1 && t.numeric_dtype() == NumericDType::F64 => t
            .numeric_value_at(0)
            .ok_or_else(|| invalid("missing number"))?
            .materialize_f64(),
        _ => return Err(invalid("expected a scalar double")),
    };
    if n.fract() != 0.0 || n < i64::MIN as f64 || n >= -(i64::MIN as f64) {
        return Err(invalid(
            "expected an integer within the signed offset range",
        ));
    }
    Ok(n as i64)
}

#[runtime_builtin(
    name = "fseek",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::filetext::fseek"
)]
async fn fseek_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    fid: Value,
    offset: Value,
    origin: Value,
) -> crate::BuiltinResult<Value> {
    evaluate(runtime.as_ref(), &fid, &offset, &origin).await
}

pub(super) async fn evaluate(
    runtime: Option<&crate::context::RuntimeContext>,
    fid: &Value,
    offset: &Value,
    origin: &Value,
) -> BuiltinResult<Value> {
    let fid = i32::try_from(integer(fid)?).map_err(|_| invalid("invalid file identifier"))?;
    let offset = integer(offset)?;
    let origin = if let Some(text) = helpers::extract_scalar_string(origin) {
        match text.to_ascii_lowercase().as_str() {
            "bof" => -1,
            "cof" => 0,
            "eof" => 1,
            _ => return Err(invalid("expected bof, cof or eof")),
        }
    } else {
        integer(origin)?
    };
    let position = match origin {
        -1 => u64::try_from(offset).ok().map(SeekFrom::Start),
        0 => Some(SeekFrom::Current(offset)),
        1 => Some(SeekFrom::End(offset)),
        _ => return Err(invalid("expected origin -1, 0 or 1")),
    };
    if (0..=2).contains(&fid) {
        return Ok(Value::Num(-1.0));
    }
    let mut operation = registry::acquire_file_in(fid, runtime)
        .map_err(|_| invalid("cannot acquire file identifier"))?;
    let denied = |_| invalid("file operation is no longer authorized");
    cooperation::checkpoint(runtime, "fseek").await?;
    operation.check_authority(runtime).map_err(denied)?;
    let moved = position.is_some_and(|pos| operation.file_mut().seek(pos).is_ok());
    operation.check_authority(runtime).map_err(denied)?;
    drop(operation);
    if moved {
        registry::clear_eof_encountered_in(fid, runtime);
    }
    Ok(Value::Num(if moved { 0.0 } else { -1.0 }))
}
