//! MATLAB-compatible `string` builtin with GPU-aware conversion semantics for RunMat.

use crate::builtins::strings::common::scalar_text_input;
use crate::context::host_allocation::HostAllocationError;
use crate::context::RuntimeContext;
use runmat_builtins::{
    BuiltinErrorDescriptor, STRING_ENCODING_EXTENSION, STRING_ERROR_INVALID_INPUT,
    STRING_EXPLICIT_GPU_EXTENSION, STRING_FORMAT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{
    decode_utf16_code_units, CharArray, ComplexTensor, IntValue, LogicalArray, NumericScalar,
    SparseTensor, StringArray, StringElement, Tensor, Utf16CodeUnit, Value,
};

use crate::builtins::common::format::{complex_to_string, format_variadic};
use crate::builtins::common::map_control_flow_with_builtin;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::common::tensor;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

const STRING_SPARSE_DENSE_ELEMENT_LIMIT: usize = 10_000_000;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::strings::core::string")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "string",
    op_kind: GpuOpKind::Custom("conversion"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Always converts on the CPU; GPU tensors are gathered to host memory before conversion.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::strings::core::string")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "string",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes:
        "Conversion builtin; not eligible for fusion and always materialises host string arrays.",
};

#[runtime_builtin(
    name = "string",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::string"
)]
async fn string_builtin(
    runtime: Option<RuntimeContext>,
    mut rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let Some(value) = rest.pop_front() else {
        return Ok(Value::String("".into()));
    };
    if crate::builtins::common::validation::value_contains_explicit_gpu(&value)
        || rest
            .iter()
            .any(crate::builtins::common::validation::value_contains_explicit_gpu)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &STRING_EXPLICIT_GPU_EXTENSION,
            "string",
        )?;
    }
    // string(t, fmt) and string(t, fmt, locale) for datetime arrays.
    if (1..=2).contains(&rest.len()) && crate::builtins::datetime::is_datetime_object(&value) {
        if let Some(array) = crate::builtins::datetime::datetime_string_array_with_format(
            &value,
            &rest[0],
            rest.get(1),
        )? {
            return Ok(Value::StringArray(array));
        }
    }
    if !rest.is_empty() {
        let extension = if rest.len() == 1 && is_encoding_call_shape(&value, &rest[0]) {
            &STRING_ENCODING_EXTENSION
        } else {
            &STRING_FORMAT_EXTENSION
        };
        crate::compatibility::ensure_builtin_extension_enabled(extension, "string")?;
    }
    if rest.is_empty() {
        let gathered = gather_if_needed_async(&value)
            .await
            .map_err(|flow| remap_string_flow(flow))?;
        let array = convert_to_string_array(gathered, StringEncoding::Utf8).await?;
        return Ok(Value::StringArray(array));
    }

    let mut args = rest;
    let format_value = gather_if_needed_async(&value)
        .await
        .map_err(|flow| remap_string_flow(flow))?;

    if args.len() == 1 {
        let arg = args.pop().unwrap();
        let gathered_arg = gather_if_needed_async(&arg)
            .await
            .map_err(|flow| remap_string_flow(flow))?;
        if let Some(encoding) =
            try_encoding_argument(runtime.as_ref(), &format_value, &gathered_arg)?
        {
            let array = convert_to_string_array(format_value, encoding).await?;
            return Ok(Value::StringArray(array));
        }
        let formatted = format_from_spec(format_value, vec![gathered_arg]).await?;
        return Ok(Value::StringArray(formatted));
    }

    let mut gathered_args = Vec::with_capacity(args.len());
    for arg in args {
        gathered_args.push(
            gather_if_needed_async(&arg)
                .await
                .map_err(|flow| remap_string_flow(flow))?,
        );
    }
    let formatted = format_from_spec(format_value, gathered_args).await?;
    Ok(Value::StringArray(formatted))
}

fn is_encoding_call_shape(first: &Value, candidate: &Value) -> bool {
    if !matches!(
        first,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) | Value::Cell(_)
    ) || has_format_placeholders(first)
    {
        return false;
    }
    if let Value::Cell(cell) = first {
        if !cell_contains_only_text_scalars(cell) {
            return false;
        }
    }
    matches!(candidate, Value::String(_))
        || matches!(candidate, Value::StringArray(array) if array.data().len() == 1)
        || matches!(candidate, Value::CharArray(array) if array.rows <= 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StringEncoding {
    Utf8,
}

fn try_encoding_argument(
    runtime: Option<&RuntimeContext>,
    first: &Value,
    candidate: &Value,
) -> BuiltinResult<Option<StringEncoding>> {
    if !matches!(
        first,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) | Value::Cell(_)
    ) {
        return Ok(None);
    }
    if has_format_placeholders(first) {
        return Ok(None);
    }
    if let Value::Cell(cell) = first {
        if !cell_contains_only_text_scalars(cell) {
            return Ok(None);
        }
    }
    let Some(text) = scalar_text_input(candidate, runtime, string_admission)? else {
        return Ok(None);
    };
    parse_encoding_text(text.as_str()).map(Some)
}

fn string_admission(runtime: &RuntimeContext, cause: HostAllocationError) -> RuntimeError {
    build_runtime_error(format!("string: host allocation: {cause}"))
        .with_builtin("string")
        .with_identifier(format!(
            "{}:{}",
            runtime.error_namespace(),
            cause.runtime_identifier_suffix()
        ))
        .with_source(cause)
        .build()
}

fn parse_encoding_text(raw: &str) -> BuiltinResult<StringEncoding> {
    let trimmed = raw.trim();
    let lowered = trimmed.to_ascii_lowercase();
    match lowered.as_str() {
        "utf-8" | "utf8" | "unicode" | "system" => Ok(StringEncoding::Utf8),
        _ => Err(string_flow(format!(
            "string: unsupported character encoding '{trimmed}'; only UTF-8 is available"
        ))),
    }
}

fn cell_contains_only_text_scalars(cell: &runmat_value::CellArray) -> bool {
    cell.data().iter().all(|ptr| match &ptr {
        Value::String(_) => true,
        Value::StringArray(sa) => sa.data().len() <= 1,
        Value::CharArray(ca) => ca.rows <= 1,
        _ => false,
    })
}

fn text_has_format_placeholder(text: &str) -> bool {
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            continue;
        }
        if let Some('%') = chars.peek() {
            chars.next();
            continue;
        }
        while matches!(chars.peek(), Some(flag) if matches!(flag, '+' | '-' | '0' | '#')) {
            chars.next();
        }
        while matches!(chars.peek(), Some(digit) if digit.is_ascii_digit()) {
            chars.next();
        }
        if let Some('.') = chars.peek() {
            chars.next();
            while matches!(chars.peek(), Some(digit) if digit.is_ascii_digit()) {
                chars.next();
            }
        }
        if let Some(conv) = chars.peek() {
            if conv.is_ascii_alphabetic() {
                return true;
            }
        }
    }
    false
}

fn has_format_placeholders(value: &Value) -> bool {
    match value {
        Value::String(s) => s.as_str().is_some_and(text_has_format_placeholder),
        Value::StringArray(sa) => sa
            .data()
            .iter()
            .any(|s| s.as_str().is_some_and(text_has_format_placeholder)),
        Value::CharArray(ca) => {
            for row in 0..ca.rows {
                let Some(units) = ca.data().get(row * ca.cols..(row + 1) * ca.cols) else {
                    return false;
                };
                // This is an extension-selection hint only. Conversion validates text below.
                let row_str = match decode_utf16_code_units(units) {
                    Ok(text) => text,
                    Err(_) => return false,
                };
                if text_has_format_placeholder(&row_str) {
                    return true;
                }
            }
            false
        }
        Value::Cell(cell) => {
            for ptr in cell.data() {
                let element = (ptr).clone();
                if has_format_placeholders(&element) {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

pub(crate) struct FormatSpecData {
    pub(crate) specs: runmat_value::ExactArrayStorage<StringElement>,
    pub(crate) shape: Vec<usize>,
}

struct ArgumentData {
    values: Vec<Value>,
    shape: Vec<usize>,
}

fn move_string_arguments(data: runmat_value::ExactArrayStorage<StringElement>) -> Vec<Value> {
    match data.try_into_owned() {
        Ok(values) => values.into_iter().map(Value::String).collect(),
        Err(shared) => shared.iter().cloned().map(Value::String).collect(),
    }
}

fn string_flow(message: impl Into<String>) -> RuntimeError {
    string_error_with_detail(&STRING_ERROR_INVALID_INPUT, message)
}

fn decoded_char_text(units: &[Utf16CodeUnit]) -> BuiltinResult<String> {
    decode_utf16_code_units(units).map_err(|source| {
        let mut builder = build_runtime_error("string: malformed UTF-16 character data")
            .with_builtin("string")
            .with_source(source);
        if let Some(identifier) = STRING_ERROR_INVALID_INPUT.identifier {
            builder = builder.with_identifier(identifier);
        }
        builder.build()
    })
}

fn string_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl Into<String>,
) -> RuntimeError {
    let detail = detail.into();
    let message = if detail.starts_with("string:") {
        detail
    } else {
        format!("{}: {detail}", error.message)
    };
    let mut builder = build_runtime_error(message).with_builtin("string");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn remap_string_flow(err: RuntimeError) -> RuntimeError {
    map_control_flow_with_builtin(err, "string")
}

pub(crate) async fn format_from_spec(
    format_value: Value,
    args: Vec<Value>,
) -> crate::BuiltinResult<StringArray> {
    format_arguments(format_value, args, false).await
}

pub(super) async fn compose_arguments(
    format_value: Value,
    args: Vec<Value>,
) -> crate::BuiltinResult<StringArray> {
    format_arguments(format_value, args, true).await
}

async fn format_arguments(
    format_value: Value,
    args: Vec<Value>,
    compose: bool,
) -> crate::BuiltinResult<StringArray> {
    let spec = extract_format_spec(format_value).await?;
    let mut arguments = Vec::with_capacity(args.len());
    for arg in args {
        arguments.push(extract_argument_data(arg).await?);
    }

    if compose && spec.specs.len() == 1 && arguments.iter().all(|arg| arg.shape.len() == 2) {
        use crate::builtins::common::format::{compose_group, validate_format_syntax};
        let fmt = spec.specs[0]
            .as_str()
            .ok_or_else(|| string_flow("string: formatSpec must not be missing"))?;
        let width = validate_format_syntax(fmt)
            .map_err(remap_string_flow)?
            .arguments;
        if width > 0 {
            let rows = arguments
                .iter()
                .find(|arg| arg.values.len() != 1)
                .map_or(1, |arg| arg.shape[0]);
            if arguments
                .iter()
                .any(|arg| arg.values.len() != 1 && arg.shape[0] != rows)
            {
                return Err(string_flow(
                    "string: data arrays must have the same number of rows",
                ));
            }
            let columns = arguments
                .iter()
                .try_fold(0usize, |sum, arg| sum.checked_add(arg.shape[1]))
                .ok_or_else(|| string_flow("string: too many data columns"))?;
            let groups = columns.div_ceil(width);
            let size = rows
                .checked_mul(groups)
                .ok_or_else(|| string_flow("string: too many output strings"))?;
            let mut result = vec![String::new(); size];
            if rows != 0 && columns != 0 {
                let mut row_values = Vec::with_capacity(columns);
                for row in 0..rows {
                    row_values.clear();
                    for arg in &arguments {
                        for column in 0..arg.shape[1] {
                            let index = if arg.values.len() == 1 {
                                0
                            } else {
                                row + column * rows
                            };
                            row_values.push(arg.values[index].clone());
                        }
                    }
                    for (group, chunk) in row_values.chunks(width).enumerate() {
                        let text = compose_group(fmt, chunk).map_err(remap_string_flow)?;

                        result[group * rows + row] = text;
                    }
                }
            }
            return StringArray::new(result, vec![rows, groups])
                .map_err(|e| string_flow(format!("string: {e}")));
        }
    }
    let (target_len, mut target_shape) = resolve_target_shape(&spec, &arguments)?;

    if target_len == 0 {
        let shape = if target_shape.is_empty() {
            if spec.shape.is_empty() {
                vec![0, 0]
            } else {
                spec.shape.clone()
            }
        } else {
            target_shape
        };
        return StringArray::new(Vec::new(), shape)
            .map_err(|e| string_flow(format!("string: {e}")));
    }

    let spec_len = spec.specs.len();
    if spec_len == 0 {
        return Err(string_flow(
            "string: formatSpec must contain at least one element when formatting with data",
        ));
    }

    for arg in &arguments {
        if target_len > 0 && arg.values.is_empty() {
            return Err(string_flow(
                "string: format data arguments must be scalars or match formatSpec size",
            ));
        }
    }

    let mut output = Vec::with_capacity(target_len);
    for idx in 0..target_len {
        let spec_idx = if spec_len == 1 { 0 } else { idx };
        let spec_str = spec.specs[spec_idx]
            .as_str()
            .ok_or_else(|| string_flow("string: formatSpec must not be missing"))?;
        let mut per_call = Vec::with_capacity(arguments.len());
        for arg in &arguments {
            let value =
                match arg.values.len() {
                    0 => continue,
                    1 => arg.values[0].clone(),
                    len if len == target_len => arg.values[idx].clone(),
                    _ => return Err(string_flow(
                        "string: format data arguments must be scalars or match formatSpec size",
                    )),
                };
            per_call.push(value);
        }
        let formatted =
            format_variadic(spec_str, &per_call).map_err(|flow| remap_string_flow(flow))?;
        output.push(formatted);
    }

    if target_shape.is_empty() {
        target_shape = if spec_len > 1 {
            spec.shape.clone()
        } else {
            vec![target_len, 1]
        };
    }

    if tensor::element_count(&target_shape) != target_len {
        target_shape = vec![target_len, 1];
    }

    StringArray::new(output, target_shape).map_err(|e| string_flow(format!("string: {e}")))
}

fn resolve_target_shape(
    spec: &FormatSpecData,
    args: &[ArgumentData],
) -> BuiltinResult<(usize, Vec<usize>)> {
    let mut target_len = spec.specs.len();
    let mut target_shape = if target_len > 1 || (target_len == 1 && !spec.shape.is_empty()) {
        spec.shape.clone()
    } else {
        Vec::new()
    };

    for arg in args {
        let len = arg.values.len();
        if len == 0 {
            continue;
        }
        if target_len == 0 {
            target_len = len;
            target_shape = arg.shape.clone();
            continue;
        }
        if len == 1 {
            continue;
        }
        if target_len == 1 {
            target_len = len;
            target_shape = arg.shape.clone();
            continue;
        }
        if len != target_len {
            return Err(string_flow(
                "string: format data arguments must be scalars or match formatSpec size",
            ));
        }
        if target_shape.is_empty() && len > 1 {
            target_shape = arg.shape.clone();
        }
    }

    if target_len == 0 {
        let shape = if spec.shape.is_empty() {
            vec![0, 0]
        } else {
            spec.shape.clone()
        };
        return Ok((0, shape));
    }

    if target_shape.is_empty() {
        target_shape = if spec.shape.is_empty() {
            vec![target_len, 1]
        } else {
            spec.shape.clone()
        };
        if spec.specs.len() == 1 && tensor::element_count(&target_shape) != target_len {
            target_shape = vec![target_len, 1];
        }
    }

    if tensor::element_count(&target_shape) != target_len {
        target_shape = vec![target_len, 1];
    }

    Ok((target_len, target_shape))
}

pub(crate) async fn extract_format_spec(value: Value) -> BuiltinResult<FormatSpecData> {
    match value {
        Value::String(s) => Ok(FormatSpecData {
            specs: runmat_value::ExactArrayStorage::unbounded(vec![s]),
            shape: vec![1, 1],
        }),
        Value::StringArray(sa) => {
            let shape = sa.shape().to_vec();
            Ok(FormatSpecData {
                specs: sa.into_parts().0,
                shape,
            })
        }
        Value::CharArray(ca) => {
            let array = char_array_to_string_array(ca, StringEncoding::Utf8)?;
            let shape = array.shape().to_vec();
            Ok(FormatSpecData {
                specs: array.into_parts().0,
                shape,
            })
        }
        Value::Cell(cell) => {
            let mut specs = Vec::with_capacity(cell.data().len());
            for col in 0..cell.cols {
                for row in 0..cell.rows {
                    let idx = row * cell.cols + col;
                    let element = &cell.data()[idx];
                    let value = (element).clone();
                    let gathered = gather_if_needed_async(&value)
                        .await
                        .map_err(|flow| remap_string_flow(flow))?;
                    let text = value_to_scalar_text(&gathered)?.ok_or_else(|| {
                        string_flow("string: formatSpec cell elements must be text scalars")
                    })?;
                    specs.push(text);
                }
            }
            Ok(FormatSpecData {
                specs: runmat_value::ExactArrayStorage::unbounded(specs),
                shape: vec![cell.rows, cell.cols],
            })
        }
        _ => Err(string_flow(
            "string: formatSpec must be text (string, char, or cellstr)",
        )),
    }
}

#[async_recursion::async_recursion(?Send)]
async fn extract_argument_data(value: Value) -> BuiltinResult<ArgumentData> {
    match value {
        Value::String(s) => Ok(ArgumentData {
            values: vec![Value::String(s)],
            shape: vec![1, 1],
        }),
        Value::StringArray(sa) => {
            let shape = sa.shape().to_vec();
            Ok(ArgumentData {
                values: move_string_arguments(sa.into_parts().0),
                shape,
            })
        }
        Value::CharArray(ca) => {
            let array = char_array_to_string_array(ca, StringEncoding::Utf8)?;
            let shape = array.shape().to_vec();
            Ok(ArgumentData {
                values: move_string_arguments(array.into_parts().0),
                shape,
            })
        }
        Value::Symbolic(expr) => Ok(ArgumentData {
            values: vec![Value::string(expr.to_string())],
            shape: vec![1, 1],
        }),
        Value::SymbolicArray(array) => Ok(ArgumentData {
            values: array
                .data()
                .iter()
                .map(|expr| Value::string(expr.to_string()))
                .collect(),
            shape: array.shape.to_vec(),
        }),
        Value::Num(n) => Ok(ArgumentData {
            values: vec![Value::Num(n)],
            shape: vec![1, 1],
        }),
        Value::Int(i) => Ok(ArgumentData {
            values: vec![Value::Int(i)],
            shape: vec![1, 1],
        }),
        Value::Bool(b) => Ok(ArgumentData {
            values: vec![Value::Num(if b { 1.0 } else { 0.0 })],
            shape: vec![1, 1],
        }),
        Value::Tensor(tensor) => tensor_into_argument_data(tensor),
        Value::SparseTensor(s) => {
            ensure_sparse_dense_conversion(&s, "format argument")?;
            if s.is_logical() {
                let logical = s.to_dense_logical().map_err(string_flow)?;
                Ok(ArgumentData {
                    values: logical
                        .data
                        .into_iter()
                        .map(|value| Value::Num(f64::from(value)))
                        .collect(),
                    shape: logical.shape.to_vec(),
                })
            } else {
                tensor_into_argument_data(s.to_dense().map_err(string_flow)?)
            }
        }
        Value::Complex(re, im) => Ok(ArgumentData {
            values: vec![Value::string(complex_to_string(re, im))],
            shape: vec![1, 1],
        }),
        Value::ComplexTensor(t) => {
            let (storage, shape) = t.into_complex_storage_and_shape();
            Ok(ArgumentData {
                values: storage
                    .materialize_f64()
                    .into_iter()
                    .map(|(re, im)| Value::string(complex_to_string(re, im)))
                    .collect(),
                shape: shape.to_vec(),
            })
        }
        Value::LogicalArray(la) => Ok(ArgumentData {
            values: la
                .data
                .into_iter()
                .map(|byte| Value::Num(if byte != 0 { 1.0 } else { 0.0 }))
                .collect(),
            shape: la.shape.to_vec(),
        }),
        Value::Cell(cell) => {
            let mut values = Vec::with_capacity(cell.data().len());
            for col in 0..cell.cols {
                for row in 0..cell.rows {
                    let idx = row * cell.cols + col;
                    let element = &cell.data()[idx];
                    let value = (element).clone();
                    let gathered = gather_if_needed_async(&value)
                        .await
                        .map_err(|flow| remap_string_flow(flow))?;
                    let value = match gathered {
                        Value::String(s) => Value::String(s),
                        Value::StringArray(sa) if sa.data().len() == 1 => {
                            Value::String(sa.data()[0].clone())
                        }
                        Value::CharArray(ca) => {
                            if ca.rows != 1 {
                                return Err(string_flow(
                                    "string: cell format arguments must contain char row vectors",
                                ));
                            }
                            Value::string(decoded_char_text(ca.data())?)
                        }
                        Value::Num(n) => Value::Num(n),
                        Value::Int(i) => Value::Int(i),
                        Value::Bool(b) => Value::Num(if b { 1.0 } else { 0.0 }),
                        Value::Tensor(t) => {
                            if !tensor::is_scalar_tensor(&t) {
                                return Err(string_flow(
                                    "string: cell format arguments must contain scalar values",
                                ));
                            }
                            Value::Num(tensor::tensor_value_f64(&t, 0))
                        }
                        Value::LogicalArray(la) => {
                            if la.data.len() != 1 {
                                return Err(string_flow(
                                    "string: cell format arguments must contain scalar values",
                                ));
                            }
                            Value::Num(if la.data[0] != 0 { 1.0 } else { 0.0 })
                        }
                        Value::Complex(re, im) => Value::string(complex_to_string(re, im)),
                        Value::Symbolic(expr) => Value::string(expr.to_string()),
                        Value::ComplexTensor(t) => {
                            if !complex_tensor_is_scalar(&t) {
                                return Err(string_flow(
                                    "string: cell format arguments must contain scalar values",
                                ));
                            }
                            Value::string(t.format_element(0))
                        }
                        other => {
                            return Err(string_flow(format!(
                                "string: unsupported cell format argument {__vt_other}; expected scalar text or numeric values", __vt_other = crate::value_text!(other)
                            )))
                        }
                    };
                    values.push(value);
                }
            }
            Ok(ArgumentData {
                values,
                shape: vec![cell.rows, cell.cols],
            })
        }
        Value::GpuTensor(handle) => {
            let gathered = gather_if_needed_async(&Value::GpuTensor(handle))
                .await
                .map_err(|flow| remap_string_flow(flow))?;
            extract_argument_data(gathered).await
        }
        Value::MException(_)
        | Value::HandleObject(_)
        | Value::ObjectArray(_)
        | Value::Object(_)
        | Value::Listener(_)
        | Value::Struct(_)
        | Value::StructArray(_)
        | Value::OutputList(_)
        | Value::Future(_)
        | Value::Task(_)
        | Value::Pool(_)
        | Value::Job(_)
        | Value::Distributed(_)
        | Value::Composite(_)
        | Value::Foreign(_) => Err(string_flow("string: unsupported format argument type")),
        Value::ScopedFunctionHandle(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::Closure(_)
        | Value::ClassRef(_) => Err(string_flow("string: unsupported format argument type")),
    }
}

#[async_recursion::async_recursion(?Send)]
async fn convert_to_string_array(
    value: Value,
    encoding: StringEncoding,
) -> BuiltinResult<StringArray> {
    if let Value::Object(obj) = &value {
        if let Some(name) = crate::object::resolve::enumeration_member_name(obj) {
            return string_scalar(name.to_owned());
        }
    }
    if let Some(array) = crate::builtins::datetime::datetime_string_array(&value)
        .map_err(|err| string_flow(err.message().to_string()))?
    {
        return Ok(array);
    }
    if let Some(array) = crate::builtins::duration::duration_string_array(&value)
        .map_err(|err| string_flow(err.message().to_string()))?
    {
        return Ok(array);
    }
    if let Some(array) = crate::builtins::datetime::calendar_duration_string_array(&value)
        .map_err(|err| string_flow(err.message().to_string()))?
    {
        return Ok(array);
    }
    match value {
        Value::Object(obj) if obj.is_class(runmat_types::standard::MISSING) =>
            StringArray::from_elements_unbounded(vec![runmat_value::StringElement::Missing],vec![1,1])
             .map_err(|err| string_flow(format!("string: {err}"))),
        Value::String(s) => StringArray::from_elements_unbounded(vec![s], vec![1, 1])
            .map_err(|e| string_flow(format!("string: {e}"))),
        Value::StringArray(sa) => Ok(sa),
        Value::CharArray(ca) => char_array_to_string_array(ca, encoding),
        Value::Symbolic(expr) => string_scalar(expr.to_string()),
        Value::SymbolicArray(array) => StringArray::new(
            array.data().iter().map(|expr| expr.to_string()).collect(),
            array.shape.to_vec(),
        )
        .map_err(|e| string_flow(format!("string: {e}"))),
        Value::Tensor(tensor) => tensor_to_string_array(tensor),
        Value::SparseTensor(sparse) => {
            ensure_sparse_dense_conversion(&sparse, "dense string array")?;
            if sparse.is_logical() {
                logical_array_to_string_array(sparse.to_dense_logical().map_err(string_flow)?)
            } else {
                tensor_to_string_array(sparse.to_dense().map_err(string_flow)?)
            }
        }
        Value::ComplexTensor(tensor) => complex_tensor_to_string_array(tensor),
        Value::LogicalArray(logical) => logical_array_to_string_array(logical),
        Value::Cell(cell) => cell_array_to_string_array(cell, encoding).await,
        Value::Num(n) => string_scalar(numeric_scalar_to_string(NumericScalar::F64(n))),
        Value::Int(i) => string_scalar(int_value_to_string(&i)),
        Value::Bool(b) => string_scalar(bool_to_string(b).to_string()),
        Value::Complex(re, im) => string_scalar(complex_scalar_to_string(re, im)),
        Value::GpuTensor(handle) => {
            // Defensive fallback: gather and retry.
            let gathered = gather_if_needed_async(&Value::GpuTensor(handle))
                .await
                .map_err(|flow| remap_string_flow(flow))?;
            convert_to_string_array(gathered, encoding).await
        }
        // string(C) of a categorical (or nominal) array gives the category
        // name of each element and <missing> for undefined elements
        // (www.mathworks.com/help/matlab/ref/string.html, "categorical").
        Value::Object(object)
            if object.is_class(runmat_types::standard::CATEGORICAL)
                || object.is_class(runmat_types::standard::NOMINAL) =>
        {
            let labels = crate::builtins::table::categorical_observation_labels(&object)
                .map_err(|err| string_flow(err.message().to_string()))?;
            let shape = match object.property("Codes") {
                Some(Value::Tensor(codes)) => codes.shape().to_vec(),
                _ => vec![labels.len(), usize::from(!labels.is_empty())],
            };
            let elements = labels
                .into_iter()
                .map(|label| match label {
                    Some(text) => runmat_value::StringElement::text(text),
                    None => runmat_value::StringElement::Missing,
                })
                .collect();
            StringArray::from_elements_unbounded(elements, shape)
                .map_err(|e| string_flow(format!("string: {e}")))
        }
        Value::ObjectArray(_) | Value::Object(_) | Value::HandleObject(_) | Value::Listener(_) => Err(string_flow(
            "string: unsupported conversion from handle-based objects. Use class-specific formatters.",
        )),
        Value::Struct(_) | Value::StructArray(_) => Err(string_flow(
            "string: structs are not supported for automatic conversion",
        )),
        Value::ScopedFunctionHandle(_) | Value::FunctionHandle(_) | Value::ExternalFunctionHandle(_) | Value::MethodFunctionHandle(_) | Value::BoundFunctionHandle(_)
        | Value::Closure(_)
        | Value::ClassRef(_)
        | Value::MException(_)
            | Value::Future(_)
            | Value::Task(_)
            | Value::Pool(_)
            | Value::Job(_)
            | Value::Distributed(_)
            | Value::Composite(_)
            | Value::Foreign(_)
        | Value::OutputList(_) => Err(
            string_flow("string: unsupported conversion for function or exception handles"),
        ),
    }
}

fn string_scalar<S: Into<StringElement>>(text: S) -> BuiltinResult<StringArray> {
    StringArray::from_elements_unbounded(vec![text.into()], vec![1, 1])
        .map_err(|e| string_flow(format!("string: {e}")))
}

fn value_to_scalar_text(value: &Value) -> BuiltinResult<Option<StringElement>> {
    match value {
        Value::String(s) => Ok(Some(s.clone())),
        Value::StringArray(sa) if sa.data().len() == 1 => Ok(Some(sa.data()[0].clone())),
        Value::CharArray(ca) if ca.rows == 1 => {
            Ok(Some(StringElement::text(decoded_char_text(ca.data())?)))
        }
        _ => Ok(None),
    }
}

fn char_array_to_string_array(
    array: CharArray,
    _encoding: StringEncoding,
) -> BuiltinResult<StringArray> {
    if array.rows == 0 {
        return string_scalar("");
    }
    let mut rows: Vec<String> = Vec::with_capacity(array.rows);
    for r in 0..array.rows {
        let start = r
            .checked_mul(array.cols)
            .ok_or_else(|| string_flow("string: character shape overflow"))?;
        let end = start
            .checked_add(array.cols)
            .ok_or_else(|| string_flow("string: character shape overflow"))?;
        let units = array
            .data()
            .get(start..end)
            .ok_or_else(|| string_flow("string: character shape exceeds payload"))?;
        rows.push(decoded_char_text(units)?);
    }
    let shape = if array.rows == 0 {
        vec![0, 1]
    } else {
        vec![array.rows, 1]
    };
    StringArray::new(rows, shape).map_err(|e| string_flow(format!("string: {e}")))
}

fn tensor_to_string_array(tensor: Tensor) -> BuiltinResult<StringArray> {
    let shape = tensor.shape().to_vec();
    let storage = tensor.into_numeric_storage().map_err(string_flow)?;
    let mut strings = Vec::with_capacity(storage.len());
    for idx in 0..storage.len() {
        let value = storage
            .value_at(idx)
            .ok_or_else(|| string_flow("string: numeric tensor storage is inconsistent"))?;
        strings.push(numeric_scalar_to_string(value));
    }
    StringArray::from_elements_unbounded(strings, shape)
        .map_err(|e| string_flow(format!("string: {e}")))
}

fn tensor_into_argument_data(tensor: Tensor) -> BuiltinResult<ArgumentData> {
    let shape = tensor.shape().to_vec();
    let storage = tensor.into_numeric_storage().map_err(string_flow)?;
    let mut values = Vec::with_capacity(storage.len());
    for idx in 0..storage.len() {
        let value = storage
            .value_at(idx)
            .ok_or_else(|| string_flow("string: numeric tensor storage is inconsistent"))?;
        values.push(numeric_scalar_to_value(value));
    }
    Ok(ArgumentData { values, shape })
}

fn numeric_scalar_to_value(value: NumericScalar) -> Value {
    match value {
        NumericScalar::F64(value) => Value::Num(value),
        NumericScalar::F32(value) => Value::Num(f64::from(value)),
        integer => Value::Int(
            integer
                .into_int_value()
                .expect("non-floating numeric scalar is integer"),
        ),
    }
}

fn numeric_scalar_to_string(value: NumericScalar) -> StringElement {
    use crate::builtins::common::format::scalar_text::{numeric_is_missing, write_numeric_text};
    if numeric_is_missing(value) {
        return StringElement::Missing;
    }
    let mut output = String::new();
    write_numeric_text(&mut output, value).expect("String formatting is infallible");
    StringElement::text(output)
}

fn complex_scalar_to_string(real: f64, imaginary: f64) -> StringElement {
    if real.is_nan() || imaginary.is_nan() {
        StringElement::Missing
    } else {
        StringElement::text(complex_to_string(real, imaginary))
    }
}

fn complex_tensor_to_string_array(tensor: ComplexTensor) -> BuiltinResult<StringArray> {
    let len = tensor::complex_tensor_element_len(&tensor);
    let mut strings = Vec::with_capacity(len);
    for idx in 0..len {
        strings.push(complex_tensor_element_to_string(&tensor, idx)?);
    }
    let (storage, shape) = tensor.into_complex_storage_and_shape();
    let result = StringArray::from_elements_unbounded(strings, shape.to_vec())
        .map_err(|e| string_flow(format!("string: {e}")));
    drop(storage);
    result
}

fn complex_tensor_element_to_string(
    tensor: &ComplexTensor,
    index: usize,
) -> BuiltinResult<StringElement> {
    use crate::builtins::common::format::scalar_text::numeric_is_missing;
    let (real, imaginary) = tensor
        .numeric_value_at(index)
        .ok_or_else(|| string_flow("string: complex tensor storage is inconsistent"))?;
    Ok(
        if numeric_is_missing(real) || numeric_is_missing(imaginary) {
            StringElement::Missing
        } else {
            StringElement::text(tensor.format_element(index))
        },
    )
}

fn logical_array_to_string_array(logical: LogicalArray) -> BuiltinResult<StringArray> {
    let mut strings = Vec::with_capacity(logical.data.len());
    for &byte in &logical.data {
        strings.push(bool_to_string(byte != 0).to_string());
    }
    StringArray::new(strings, logical.shape.to_vec())
        .map_err(|e| string_flow(format!("string: {e}")))
}

async fn cell_array_to_string_array(
    cell: runmat_value::CellArray,
    _encoding: StringEncoding,
) -> BuiltinResult<StringArray> {
    let mut strings = Vec::with_capacity(cell.data().len());
    for col in 0..cell.cols {
        for row in 0..cell.rows {
            let idx = row * cell.cols + col;
            let element = &cell.data()[idx];
            let value = (element).clone();
            let gathered = gather_if_needed_async(&value)
                .await
                .map_err(|flow| remap_string_flow(flow))?;
            strings.push(cell_element_to_string(&gathered)?);
        }
    }
    StringArray::from_elements_unbounded(strings, vec![cell.rows, cell.cols])
        .map_err(|e| string_flow(format!("string: {e}")))
}

fn cell_element_to_string(value: &Value) -> BuiltinResult<StringElement> {
    if let Some(array) = crate::builtins::datetime::datetime_string_array(value)
        .map_err(|err| string_flow(err.message().to_string()))?
    {
        if array.data().len() == 1 {
            return Ok(array.data()[0].clone());
        }
        return Err(string_flow("string: cell datetime values must be scalar"));
    }
    if let Some(array) = crate::builtins::duration::duration_string_array(value)
        .map_err(|err| string_flow(err.message().to_string()))?
    {
        if array.data().len() == 1 {
            return Ok(array.data()[0].clone());
        }
        return Err(string_flow("string: cell duration values must be scalar"));
    }
    match value {
        Value::String(s) => Ok(s.clone()),
        Value::StringArray(sa) => {
            if sa.data().len() == 1 {
                Ok(sa.data()[0].clone())
            } else {
                Err(string_flow(
                    "string: cell elements must contain string scalars, not string arrays",
                ))
            }
        }
        Value::CharArray(ca) => {
            if ca.rows == 1 || (ca.rows == 0 && ca.cols == 0) {
                decoded_char_text(ca.data()).map(StringElement::text)
            } else {
                Err(string_flow(
                    "string: cell character arrays must be row vectors",
                ))
            }
        }
        Value::Num(n) => Ok(numeric_scalar_to_string(NumericScalar::F64(*n))),
        Value::Int(i) => Ok(StringElement::text(int_value_to_string(i))),
        Value::Bool(b) => Ok(StringElement::text(bool_to_string(*b))),
        Value::LogicalArray(array) => {
            if array.data.len() == 1 {
                Ok(StringElement::text(bool_to_string(array.data[0] != 0)))
            } else {
                Err(string_flow("string: cell logical values must be scalar"))
            }
        }
        Value::Tensor(t) => {
            if tensor::is_scalar_tensor(t) {
                if let Some(value) = t.integer_storage().and_then(|storage| storage.value_at(0)) {
                    Ok(StringElement::text(int_value_to_string(&value)))
                } else {
                    Ok(numeric_scalar_to_string(t.numeric_value_at(0).ok_or_else(
                        || string_flow("string: scalar tensor storage is inconsistent"),
                    )?))
                }
            } else {
                Err(string_flow("string: cell numeric values must be scalar"))
            }
        }
        Value::Complex(re, im) => Ok(complex_scalar_to_string(*re, *im)),
        Value::ComplexTensor(t) => {
            if complex_tensor_is_scalar(t) {
                complex_tensor_element_to_string(t, 0)
            } else {
                Err(string_flow("string: cell complex values must be scalar"))
            }
        }
        other => Err(string_flow(format!(
            "string: unsupported cell element type {}; expected text or scalar values",
            crate::value_text!(other)
        ))),
    }
}

fn complex_tensor_is_scalar(tensor: &ComplexTensor) -> bool {
    tensor.shape().iter().product::<usize>() == 1
}

fn ensure_sparse_dense_conversion(sparse: &SparseTensor, target: &str) -> BuiltinResult<()> {
    let total_elements = sparse
        .rows
        .checked_mul(sparse.cols)
        .ok_or_else(|| string_flow("string: sparse matrix dimensions overflow"))?;
    if total_elements > STRING_SPARSE_DENSE_ELEMENT_LIMIT {
        return Err(string_flow(format!(
            "string: cannot convert sparse tensor {}x{} with {} stored entries to {target} ({} elements exceeds safe threshold)",
            sparse.rows,
            sparse.cols,
            sparse.nnz(),
            total_elements
        )));
    }
    Ok(())
}

fn bool_to_string(value: bool) -> &'static str {
    if value {
        "true"
    } else {
        "false"
    }
}

fn int_value_to_string(value: &IntValue) -> String {
    match value {
        IntValue::I8(v) => v.to_string(),
        IntValue::I16(v) => v.to_string(),
        IntValue::I32(v) => v.to_string(),
        IntValue::I64(v) => v.to_string(),
        IntValue::U8(v) => v.to_string(),
        IntValue::U16(v) => v.to_string(),
        IntValue::U32(v) => v.to_string(),
        IntValue::U64(v) => v.to_string(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::common::test_support;
    use runmat_builtins::STRING_DESCRIPTOR;
    use runmat_value::{
        CellArray, IntValue, IntegerComplexStorage, IntegerStorage, StringArray, StructValue,
    };

    fn string_builtin(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        futures::executor::block_on(super::string_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(
                std::iter::once(value).chain(rest).collect(),
            ),
        ))
    }

    fn error_message(err: crate::RuntimeError) -> String {
        err.message().to_string()
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_numeric_scalar() {
        let empty = futures::executor::block_on(super::string_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .unwrap();
        assert_eq!(empty, Value::String("".into()));
        let out = string_builtin(Value::Num(42.0), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec!["42".to_string()]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_numeric_tensor_preserves_shape() {
        let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let out = string_builtin(Value::Tensor(tensor), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![2, 2]);
                assert_eq!(sa.data(), vec!["1", "2", "3", "4"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn string_preserves_full_rank_zero_and_rank_one_tensor_shapes() {
        let Value::StringArray(scalar) = string_builtin(
            Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap()),
            Vec::new(),
        )
        .unwrap() else {
            panic!("expected string array");
        };
        assert!(scalar.shape.is_empty());
        assert_eq!(scalar.data(), vec!["7"]);

        let Value::StringArray(vector) = string_builtin(
            Value::Tensor(Tensor::new(vec![2.0, 3.0], vec![2]).unwrap()),
            Vec::new(),
        )
        .unwrap() else {
            panic!("expected string array");
        };
        assert_eq!(vector.shape, vec![2]);
        assert_eq!(vector.data(), vec!["2", "3"]);

        let complex = ComplexTensor::new(vec![(1.5, -2.0)], Vec::new()).unwrap();
        let expected = complex.format_element(0);
        let Value::StringArray(scalar) =
            string_builtin(Value::ComplexTensor(complex), Vec::new()).unwrap()
        else {
            panic!("expected string array");
        };
        assert!(scalar.shape.is_empty());
        assert_eq!(scalar.data(), vec![expected]);

        let argument = futures::executor::block_on(extract_argument_data(Value::ComplexTensor(
            ComplexTensor::new(vec![(1.5, -2.0)], Vec::new()).unwrap(),
        )))
        .unwrap();
        assert!(argument.shape.is_empty());
        assert!(matches!(&argument.values[..], [Value::String(_)]));
    }

    #[test]
    fn string_from_logical_sparse_uses_boolean_text() {
        let sparse =
            SparseTensor::new_logical(2, 2, vec![0, 1, 2], vec![1, 0]).expect("logical sparse");
        let out = string_builtin(Value::SparseTensor(sparse), Vec::new()).expect("string");
        let Value::StringArray(out) = out else {
            panic!("expected string array");
        };
        assert_eq!(out.shape, vec![2, 2]);
        assert_eq!(out.data(), vec!["false", "true", "true", "false"]);
    }

    #[test]
    fn string_from_native_single_tensor_uses_authoritative_values() {
        let tensor = Tensor::from_f32(vec![1.25, -2.5], vec![1, 2]).expect("native single tensor");
        let out = string_builtin(Value::Tensor(tensor), Vec::new()).expect("string");
        match out {
            Value::StringArray(array) => {
                assert_eq!(array.shape, vec![1, 2]);
                assert_eq!(array.data(), vec!["1.25", "-2.5"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_integer_tensor_preserves_exact_storage_values() {
        let tensor = Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993]),
            vec![1, 2],
        )
        .expect("integer tensor");
        let out = string_builtin(Value::Tensor(tensor), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 2]);
                assert_eq!(sa.data(), vec!["18446744073709551615", "9007199254740993"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_signed_integer_tensor_preserves_exact_storage_values() {
        let tensor = Tensor::new_integer(
            IntegerStorage::I64(vec![i64::MIN, -9_007_199_254_740_993]),
            vec![1, 2],
        )
        .expect("integer tensor");
        let out = string_builtin(Value::Tensor(tensor), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 2]);
                assert_eq!(sa.data(), vec!["-9223372036854775808", "-9007199254740993"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_complex_integer_tensor_preserves_exact_storage_values() {
        let storage = IntegerComplexStorage::new(
            IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993]),
            IntegerStorage::U64(vec![7, 0]),
        )
        .expect("matching integer complex storage");
        let tensor = ComplexTensor::new_integer(storage, vec![1, 2]).expect("complex integer");
        let out = string_builtin(Value::ComplexTensor(tensor), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 2]);
                assert_eq!(
                    sa.data(),
                    vec!["18446744073709551615+7i", "9007199254740993"]
                );
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_logical_array_uses_boolean_text() {
        let logical = LogicalArray::new(vec![1, 0, 1], vec![1, 3]).unwrap();
        let out = string_builtin(Value::LogicalArray(logical), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 3]);
                assert_eq!(sa.data(), vec!["true", "false", "true"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_char_array_produces_column_vector() {
        let chars = CharArray::from_unicode_scalars("abc".chars().collect(), 1, 3).unwrap();
        let out = string_builtin(Value::CharArray(chars), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec!["abc"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_cell_array() {
        let cell = CellArray::new(vec![Value::Bool(true), Value::Int(IntValue::I32(7))], 1, 2)
            .expect("cell array");
        let out = string_builtin(Value::Cell(cell), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 2]);
                assert_eq!(sa.data(), vec!["true", "7"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_cell_array_column_major() {
        let cell = CellArray::new(
            vec![
                Value::Int(IntValue::I32(1)),
                Value::Int(IntValue::I32(2)),
                Value::Int(IntValue::I32(3)),
                Value::Int(IntValue::I32(4)),
            ],
            2,
            2,
        )
        .expect("cell array");
        let out = string_builtin(Value::Cell(cell), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![2, 2]);
                assert_eq!(sa.data(), vec!["1", "3", "2", "4"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_cell_scalar_integer_tensor_uses_exact_storage() {
        let tensor =
            Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1])
                .expect("integer tensor");
        let cell = CellArray::new(vec![Value::Tensor(tensor)], 1, 1)
            .expect("cell with scalar integer tensor");
        let out = string_builtin(Value::Cell(cell), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec!["9007199254740993"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_from_cell_scalar_complex_integer_tensor_uses_exact_storage() {
        let storage = IntegerComplexStorage::new(
            IntegerStorage::I64(vec![1]),
            IntegerStorage::I64(vec![i64::MIN]),
        )
        .expect("matching integer complex storage");
        let tensor = ComplexTensor::new_integer(storage, vec![1, 1]).expect("complex integer");
        let cell = CellArray::new(vec![Value::ComplexTensor(tensor)], 1, 1)
            .expect("cell with scalar complex integer tensor");
        let out = string_builtin(Value::Cell(cell), Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec![format!("1-{}i", i64::MIN.unsigned_abs())]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_cell_element_requires_scalar_numeric() {
        let tensor = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
        let cell =
            CellArray::new(vec![Value::Tensor(tensor)], 1, 1).expect("cell with numeric tensor");
        let err = error_message(string_builtin(Value::Cell(cell), Vec::new()).unwrap_err());
        assert!(err.contains("cell numeric values must be scalar"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_rejects_struct_input() {
        let err = error_message(
            string_builtin(Value::Struct(StructValue::new()), Vec::new()).expect_err("string"),
        );
        assert!(err.contains("structs are not supported"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_errors_on_unsupported_encoding() {
        let err = error_message(
            string_builtin(
                Value::CharArray(CharArray::new_row("abc")),
                vec![Value::from("UTF-16")],
            )
            .unwrap_err(),
        );
        assert!(
            err.contains("unsupported character encoding"),
            "unexpected error message: {err}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_accepts_system_encoding_alias() {
        let out = string_builtin(
            Value::CharArray(CharArray::new_row("hello")),
            vec![Value::from("system")],
        )
        .expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec!["hello"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_encoding_allows_percent_literal() {
        let out = string_builtin(
            Value::CharArray(CharArray::new_row("100% Done")),
            vec![Value::from("utf8")],
        )
        .expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec!["100% Done"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_format_spec_cell_requires_text_scalars() {
        let cell = CellArray::new(vec![Value::Num(1.0)], 1, 1).expect("cell");
        let err = error_message(
            string_builtin(Value::Cell(cell), vec![Value::from("data")]).expect_err("string"),
        );
        assert!(
            err.contains("formatSpec cell elements must be text scalars"),
            "unexpected error: {err}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_format_cell_argument_requires_scalar_values() {
        let tensor = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
        let cell = CellArray::new(vec![Value::Tensor(tensor)], 1, 1).expect("cell argument values");
        let err = error_message(
            string_builtin(Value::from("%d"), vec![Value::Cell(cell)]).expect_err("string"),
        );
        assert!(err.contains("cell format arguments must contain scalar values"));
    }

    #[test]
    fn string_rejects_oversized_sparse_tensor_before_densifying() {
        let sparse = SparseTensor::zeros(STRING_SPARSE_DENSE_ELEMENT_LIMIT + 1, 1);
        let err = string_builtin(Value::SparseTensor(sparse), Vec::new()).unwrap_err();

        assert_eq!(err.identifier(), Some("RunMat:string:InvalidInput"));
        assert!(err.message().contains("exceeds safe threshold"));
    }

    #[test]
    fn string_format_rejects_oversized_sparse_argument_before_densifying() {
        let sparse = SparseTensor::zeros(STRING_SPARSE_DENSE_ELEMENT_LIMIT + 1, 1);
        let err = string_builtin(Value::from("%g"), vec![Value::SparseTensor(sparse)]).unwrap_err();

        assert_eq!(err.identifier(), Some("RunMat:string:InvalidInput"));
        assert!(err.message().contains("format argument"));
        assert!(err.message().contains("exceeds safe threshold"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_handles_large_unsigned_int() {
        let value = Value::Int(IntValue::U64(u64::MAX));
        let out = string_builtin(value, Vec::new()).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec![u64::MAX.to_string()]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[test]
    fn string_descriptor_signatures_cover_core_forms() {
        let labels: Vec<&str> = STRING_DESCRIPTOR
            .signatures
            .iter()
            .map(|signature| signature.label)
            .collect();
        assert_eq!(
            labels,
            vec![
                "S = string()",
                "S = string(X)",
                "S = string(X, encoding)",
                "S = string(formatSpec, A...)",
            ]
        );

        let codes: Vec<&str> = STRING_DESCRIPTOR
            .errors
            .iter()
            .map(|error| error.code)
            .collect();
        assert_eq!(codes, vec!["RM.STRING.INVALID_INPUT"]);
    }

    #[test]
    fn string_struct_input_uses_stable_identifier() {
        let err = string_builtin(Value::Struct(StructValue::new()), Vec::new()).unwrap_err();
        assert_eq!(err.identifier(), Some("RunMat:string:InvalidInput"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_format_numeric_scalar() {
        let out = string_builtin(Value::from("%d"), vec![Value::Num(7.0)]).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec!["7"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_format_broadcast_over_tensor() {
        let tensor = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
        let out =
            string_builtin(Value::from("Trial %d"), vec![Value::Tensor(tensor)]).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 3]);
                assert_eq!(sa.data(), vec!["Trial 1", "Trial 2", "Trial 3"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[test]
    fn string_format_integer_tensor_preserves_wide_values() {
        let tensor = Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993]),
            vec![1, 2],
        )
        .expect("integer tensor");
        let out = string_builtin(Value::from("%u"), vec![Value::Tensor(tensor)]).expect("string");
        match out {
            Value::StringArray(array) => {
                assert_eq!(array.shape, vec![1, 2]);
                assert_eq!(
                    array.data(),
                    vec![u64::MAX.to_string(), "9007199254740993".to_string()]
                );
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_format_string_array_spec_alignment() {
        let spec = StringArray::new(vec!["[%d]".into(), "Value %d".into()], vec![1, 2]).unwrap();
        let tensor = Tensor::new(vec![5.0, 6.0], vec![1, 2]).unwrap();
        let out =
            string_builtin(Value::StringArray(spec), vec![Value::Tensor(tensor)]).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 2]);
                assert_eq!(sa.data(), vec!["[5]", "Value 6"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_format_prefers_placeholders_over_encoding_hint() {
        let out = string_builtin(Value::from("%s"), vec![Value::from("UTF-8")]).expect("string");
        match out {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec!["UTF-8"]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_format_mismatched_lengths_errors() {
        let spec = StringArray::new(vec!["%d".into(), "%d".into()], vec![2, 1]).unwrap();
        let tensor = Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap();
        let err = error_message(
            string_builtin(Value::StringArray(spec), vec![Value::Tensor(tensor)]).unwrap_err(),
        );
        assert!(err.contains("must be scalars or match formatSpec size"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_gpu_numeric_tensor() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![10.0, 20.0], vec![1, 2]).unwrap();
            let data = tensor.as_f64_slice().expect("double tensor");
            let view = runmat_accelerate_api::HostTensorView {
                data,
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result = string_builtin(Value::GpuTensor(handle), Vec::new())
                .expect("gpu string conversion");
            match result {
                Value::StringArray(sa) => {
                    assert_eq!(sa.shape, vec![1, 2]);
                    assert_eq!(sa.data(), vec!["10", "20"]);
                }
                other => panic!("expected string array, got {other:?}"),
            }
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn string_strict_mode_gates_explicit_gpu_before_provider_access() {
        let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("admit unregistered resident fixture")
            .handle;
        let handle = handle
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .expect("admit provenance view");
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = futures::executor::block_on(super::string_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::GpuTensor(
                handle,
            )]),
        ))
        .expect_err("strict mode rejects explicit GPU input before gather");
        assert_eq!(
            error.identifier(),
            STRING_EXPLICIT_GPU_EXTENSION.error_identifier
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[cfg(feature = "wgpu")]
    fn string_wgpu_numeric_tensor_matches_cpu() {
        let _ = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
            runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
        );
        let tensor = Tensor::new(vec![4.0, 5.0, 6.0], vec![1, 3]).unwrap();
        let cpu = string_builtin(Value::Tensor(tensor.clone()), Vec::new())
            .expect("cpu string conversion");
        let data = tensor.as_f64_slice().expect("double tensor");
        let view = runmat_accelerate_api::HostTensorView {
            data,
            shape: tensor.shape(),
        };
        let handle = runmat_accelerate_api::provider()
            .unwrap()
            .upload(&view)
            .expect("gpu upload");
        let gpu =
            string_builtin(Value::GpuTensor(handle), Vec::new()).expect("gpu string conversion");
        match (cpu, gpu) {
            (Value::StringArray(expect), Value::StringArray(actual)) => {
                assert_eq!(actual.shape, expect.shape);
                assert_eq!(actual.data(), expect.data());
            }
            other => panic!("unexpected results {other:?}"),
        }
    }
}
