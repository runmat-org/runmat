//! MATLAB text compatibility helpers that do not warrant larger domain modules yet.

use encoding_rs::Encoding;
use runmat_builtins::{
    MAT2STR_DESCRIPTOR, MAT2STR_ERROR_TOO_MANY_OUTPUTS, MAT2STR_INTEGER_PRECISION_EXTENSION,
    MAT2STR_TEXT_INPUT_EXTENSION, NATIVE2UNICODE_DESCRIPTOR, NATIVE2UNICODE_ERROR_TOO_MANY_OUTPUTS,
    SSCANF_DESCRIPTOR, SSCANF_ERROR_TOO_MANY_OUTPUTS, STR2NUM_DESCRIPTOR,
    STR2NUM_ERROR_TOO_MANY_OUTPUTS, STRTOK_DESCRIPTOR, STRTOK_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_value::{
    encode_utf16_code_units, CharArray, IntValue, LogicalArray, NumericScalar, StringArray, Tensor,
    Utf16CodeUnit, Utf8Text, Value,
};

use crate::builtins::common::broadcast as matlab_broadcast;
use crate::builtins::common::map_control_flow_with_builtin;
use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::strings::common::{
    char_row_to_string_slice, contains_numeric_or_resident_text_input, scalar_text_input,
    text_input_admission, TextInput,
};
use crate::builtins::strings::core::numeric_length::parse_nonnegative_usize;
use crate::{build_runtime_error, gather_if_needed_async, make_cell_with_shape, BuiltinResult};

pub(crate) fn compat_error(name: &str, message: impl Into<String>) -> crate::RuntimeError {
    build_runtime_error(message).with_builtin(name).build()
}

fn decoded_char_row(array: &CharArray, row: usize, fn_name: &str) -> BuiltinResult<String> {
    char_row_to_string_slice(array.data(), array.cols, row)
        .map_err(|error| compat_error(fn_name, format!("{fn_name}: {error}")))
}

fn map_flow(name: &'static str) -> impl Fn(crate::RuntimeError) -> crate::RuntimeError {
    move |err| map_control_flow_with_builtin(err, name)
}

#[runtime_builtin(
    name = "strtok",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::compat"
)]
async fn strtok_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    text: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &STRTOK_DESCRIPTOR,
        &STRTOK_ERROR_TOO_MANY_OUTPUTS,
        "strtok",
    )?;
    if rest.len() > 1 {
        return Err(compat_error(
            "strtok",
            "strtok: expected text and optional delimiters",
        ));
    }
    if contains_numeric_or_resident_text_input(&text)
        || rest
            .first()
            .is_some_and(contains_numeric_or_resident_text_input)
    {
        return Err(compat_error(
            "strtok",
            "strtok: expected host text and a text delimiter",
        ));
    }
    let text = gather_if_needed_async(&text)
        .await
        .map_err(map_flow("strtok"))?;
    let delimiter_owner = if let Some(value) = rest.first() {
        Some(
            gather_if_needed_async(value)
                .await
                .map_err(map_flow("strtok"))?,
        )
    } else {
        None
    };
    let delimiters = if let Some(value) = delimiter_owner.as_ref() {
        scalar_text_input(value, runtime.as_ref(), |runtime, cause| {
            text_input_admission("strtok", runtime, cause)
        })?
        .ok_or_else(|| compat_error("strtok", "strtok: expected text delimiters"))?
    } else {
        TextInput::Borrowed(" \t\n\r")
    };
    let (tokens, remainders) =
        map_text_pair_preserve(&text, "strtok", |s| strtok_pair(s, delimiters.as_str()))?;
    match crate::output_count::current_output_count() {
        Some(0) => Ok(Value::output_list(Vec::new())),
        Some(1) => Ok(Value::output_list(vec![tokens])),
        Some(n) => Ok(crate::output_count::output_list_with_padding(
            n,
            vec![tokens, remainders],
        )),
        None => Ok(tokens),
    }
}

#[runtime_builtin(
    name = "str2num",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::compat"
)]
async fn str2num_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    text: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::output_count::validate_bounded_outputs(
        &STR2NUM_DESCRIPTOR,
        &STR2NUM_ERROR_TOO_MANY_OUTPUTS,
        "str2num",
    )?;
    let method = str2num_evaluation_method(runtime.as_ref(), rest.view())?;
    if contains_numeric_or_resident_text_input(&text) {
        return Err(compat_error(
            "str2num",
            "str2num: expected a string scalar or character array",
        ));
    }
    let text = gather_if_needed_async(&text)
        .await
        .map_err(map_flow("str2num"))?;
    let text = scalar_text_input(&text, runtime.as_ref(), |runtime, cause| {
        text_input_admission("str2num", runtime, cause)
    })?
    .ok_or_else(|| compat_error("str2num", "str2num: expected a text scalar"))?;
    let runtime = runtime.ok_or_else(|| {
        crate::context::RuntimeCapabilityError::new(
            crate::context::RuntimeCapability::SourceEvaluation,
            "evaluate str2num numeric expression",
        )
        .into_runtime_error()
    })?;
    let request = crate::context::SessionSourceEvaluation::prepare_numeric_text(
        &runtime,
        text.as_str(),
        method,
    )?;
    let result = request.evaluate(runtime).await?;
    result.try_map_owned(
        |sequence| {
            let value = sequence.as_slice().first().cloned();
            let ok = value.is_some();
            Ok(str2num_outputs(
                value.unwrap_or_else(|| Value::Tensor(Tensor::zeros(vec![0, 0]))),
                ok,
            ))
        },
        |error| error.into_runtime_error(),
    )
}

fn str2num_evaluation_method(
    runtime: Option<&crate::context::RuntimeContext>,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<crate::context::NumericTextEvaluation> {
    use crate::context::NumericTextEvaluation;
    match (rest.len(), rest.get(0), rest.get(1)) {
        (0, _, _) => Ok(NumericTextEvaluation::All),
        (2, Some(name), Some(value)) => {
            let name = scalar_text_input(name, runtime, |runtime, cause| {
                text_input_admission("str2num", runtime, cause)
            })?
            .ok_or_else(|| compat_error("str2num", "str2num: expected a text scalar"))?;
            if !name.as_str().eq_ignore_ascii_case("Evaluation") {
                return Err(compat_error(
                    "str2num",
                    "str2num: expected one Evaluation name-value option",
                ));
            }
            let method = scalar_text_input(value, runtime, |runtime, cause| {
                text_input_admission("str2num", runtime, cause)
            })?
            .ok_or_else(|| compat_error("str2num", "str2num: expected a text scalar"))?;
            if method.as_str().eq_ignore_ascii_case("all") {
                Ok(NumericTextEvaluation::All)
            } else if method.as_str().eq_ignore_ascii_case("restricted") {
                Ok(NumericTextEvaluation::Restricted)
            } else {
                Err(compat_error(
                    "str2num",
                    "str2num: Evaluation must be 'all' or 'restricted'",
                ))
            }
        }
        _ => Err(compat_error(
            "str2num",
            "str2num: expected one Evaluation name-value option",
        )),
    }
}

fn str2num_outputs(value: Value, ok: bool) -> Value {
    match crate::output_count::current_output_count() {
        Some(0) => Value::output_list(Vec::new()),
        Some(1) => Value::output_list(vec![value]),
        Some(n) => crate::output_count::output_list_with_padding(n, vec![value, Value::Bool(ok)]),
        None => value,
    }
}

#[runtime_builtin(
    name = "mat2str",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::compat"
)]
async fn mat2str_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &MAT2STR_DESCRIPTOR,
        &MAT2STR_ERROR_TOO_MANY_OUTPUTS,
        "mat2str",
    )?;
    if rest.len() > 2 {
        return Err(compat_error(
            "mat2str",
            "mat2str: expected A, A,n, A,'class', or A,n,'class'",
        ));
    }
    reject_explicit_gpu_text_sink(&value, "mat2str", "input array")?;
    if matches!(
        value,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    ) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &MAT2STR_TEXT_INPUT_EXTENSION,
            "mat2str",
        )?;
    }

    let mut precision = None;
    let mut include_class = false;
    for (index, arg) in rest.iter().enumerate() {
        reject_explicit_gpu_text_sink(arg, "mat2str", "precision")?;
        if let Some(keyword) = scalar_text_input(arg, runtime.as_ref(), |runtime, cause| {
            text_input_admission("mat2str", runtime, cause)
        })? {
            if keyword.as_str().eq_ignore_ascii_case("class") && index + 1 == rest.len() {
                include_class = true;
                continue;
            }
            return Err(compat_error(
                "mat2str",
                "mat2str: the only supported text option is final 'class'",
            ));
        }
        if precision.is_some() || include_class {
            return Err(compat_error(
                "mat2str",
                "mat2str: precision must precede the optional 'class' flag",
            ));
        }
        if is_typed_integer_value(arg) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &MAT2STR_INTEGER_PRECISION_EXTENSION,
                "mat2str",
            )?;
        }
        let arg = gather_if_needed_async(arg)
            .await
            .map_err(map_flow("mat2str"))?;
        let parsed = parse_nonnegative_usize(&arg, "mat2str")?;
        if parsed == 0 {
            return Err(compat_error(
                "mat2str",
                "mat2str: precision must be a positive integer scalar",
            ));
        }
        precision = Some(parsed);
    }
    let value = gather_if_needed_async(&value)
        .await
        .map_err(map_flow("mat2str"))?;
    Ok(Value::CharArray(CharArray::new_row(&mat2str_value(
        &value,
        precision,
        include_class,
    )?)))
}

#[runtime_builtin(
    name = "native2unicode",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::compat"
)]
async fn native2unicode_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    bytes: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &NATIVE2UNICODE_DESCRIPTOR,
        &NATIVE2UNICODE_ERROR_TOO_MANY_OUTPUTS,
        "native2unicode",
    )?;
    if rest.len() > 1 {
        return Err(compat_error(
            "native2unicode",
            "native2unicode: expected bytes and optional encoding",
        ));
    }
    reject_explicit_gpu_text_sink(&bytes, "native2unicode", "byte vector")?;
    let bytes = gather_if_needed_async(&bytes)
        .await
        .map_err(map_flow("native2unicode"))?;
    if matches!(&bytes, Value::String(_) | Value::CharArray(_))
        || matches!(&bytes, Value::StringArray(array) if array.data().len() == 1)
    {
        return Ok(bytes);
    }
    let encoding_owner = if let Some(value) = rest.first() {
        reject_explicit_gpu_text_sink(value, "native2unicode", "encoding")?;
        Some(
            gather_if_needed_async(value)
                .await
                .map_err(map_flow("native2unicode"))?,
        )
    } else {
        None
    };
    let encoding = if let Some(value) = encoding_owner.as_ref() {
        scalar_text_input(value, runtime.as_ref(), |runtime, cause| {
            text_input_admission("native2unicode", runtime, cause)
        })?
        .ok_or_else(|| compat_error("native2unicode", "native2unicode: expected text encoding"))?
    } else {
        TextInput::Borrowed("UTF-8")
    };
    let shape = byte_vector_shape(&bytes, "native2unicode")?;
    let bytes = bytes_from_value(&bytes, "native2unicode")?;
    decode_bytes(&bytes, encoding.as_str(), shape)
}

fn reject_explicit_gpu_text_sink(value: &Value, name: &str, role: &str) -> BuiltinResult<()> {
    if matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_explicit(handle))
    {
        return Err(compat_error(
            name,
            format!("{name}: explicit gpuArray {role} is not supported"),
        ));
    }
    Ok(())
}

fn is_typed_integer_value(value: &Value) -> bool {
    match value {
        Value::Int(_) => true,
        Value::Tensor(tensor) => tensor.integer_storage().is_some(),
        Value::GpuTensor(handle) => runmat_accelerate_api::handle_integer_type(handle).is_some(),
        _ => false,
    }
}

#[runtime_builtin(
    name = "sscanf",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::compat"
)]
async fn sscanf_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    text: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &SSCANF_DESCRIPTOR,
        &SSCANF_ERROR_TOO_MANY_OUTPUTS,
        "sscanf",
    )?;
    if rest.len() > 2 {
        return Err(compat_error(
            "sscanf",
            "sscanf: expected text, format, and optional size",
        ));
    }
    if contains_numeric_or_resident_text_input(&text)
        || rest
            .first()
            .is_some_and(contains_numeric_or_resident_text_input)
    {
        return Err(compat_error(
            "sscanf",
            "sscanf: expected host text and a host text format",
        ));
    }
    let text = gather_if_needed_async(&text)
        .await
        .map_err(map_flow("sscanf"))?;
    let text = scalar_text_input(&text, runtime.as_ref(), |runtime, cause| {
        text_input_admission("sscanf", runtime, cause)
    })?
    .ok_or_else(|| compat_error("sscanf", "sscanf: expected a text scalar"))?;
    let format_owner = if let Some(format) = rest.first() {
        Some(
            gather_if_needed_async(format)
                .await
                .map_err(map_flow("sscanf"))?,
        )
    } else {
        None
    };
    let format = if let Some(format) = format_owner.as_ref() {
        scalar_text_input(format, runtime.as_ref(), |runtime, cause| {
            text_input_admission("sscanf", runtime, cause)
        })?
        .ok_or_else(|| compat_error("sscanf", "sscanf: expected a text scalar"))?
    } else {
        TextInput::Borrowed("%f")
    };
    let size = if let Some(size) = rest.get(1) {
        let size = gather_if_needed_async(size)
            .await
            .map_err(map_flow("sscanf"))?;
        Some(scan_size_from_value(&size)?)
    } else {
        None
    };
    let scan = sscanf_scan(text.as_str(), format.as_str(), size)?;
    match crate::output_count::current_output_count() {
        Some(0) => Ok(Value::output_list(Vec::new())),
        Some(1) => Ok(Value::output_list(vec![scan.value])),
        Some(n) => Ok(crate::output_count::output_list_with_padding(
            n,
            vec![
                scan.value,
                Value::Num(scan.count as f64),
                Value::CharArray(CharArray::new_row(&scan.errmsg)),
                Value::Num(scan.next_index as f64),
            ],
        )),
        None => Ok(scan.value),
    }
}

pub(crate) fn scalar_text(value: &Value, fn_name: &str) -> BuiltinResult<String> {
    match value {
        Value::String(text) => text
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| compat_error(fn_name, format!("{fn_name}: text must not be missing"))),
        Value::StringArray(array) if array.data().len() == 1 => array.data()[0]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| compat_error(fn_name, format!("{fn_name}: text must not be missing"))),
        Value::CharArray(array) if array.rows == 0 => Ok(String::new()),
        Value::CharArray(array) if array.rows == 1 => decoded_char_row(array, 0, fn_name),
        other => Err(compat_error(
            fn_name,
            format!(
                "{fn_name}: expected a text scalar, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

pub(crate) use super::pattern::source::{pattern_source, whole::WholePatternWork, PatternSource};

pub(crate) fn pattern_regex(value: &Value, fn_name: &str) -> BuiltinResult<String> {
    pattern_regex_with_case(value, fn_name, false)
}

pub(crate) fn pattern_regex_with_case(
    value: &Value,
    fn_name: &str,
    ignore_case: bool,
) -> BuiltinResult<String> {
    match value {
        Value::Object(object) if object.is_class(runmat_types::standard::PATTERN) => {
            let source = pattern_source(object).ok_or_else(|| {
                compat_error(fn_name, format!("{fn_name}: invalid pattern object"))
            })?;
            if matches!(
                source,
                PatternSource::Decimal(_) | PatternSource::Regexp { .. }
            ) {
                let runtime = crate::context::legacy::active();
                crate::context::host_allocation::require_unbounded_workspace(
                    runtime.as_ref(),
                    "pattern",
                    "this consumer requires an unbounded regex workspace for typed patterns",
                )?;
            }
            pattern_regex_funded(value, fn_name, ignore_case)
        }
        _ => pattern_regex_funded(value, fn_name, ignore_case),
    }
}

/// Lower text or a Pattern to expression text for a consumer that has
/// already admitted its regex scratch through the shared regex owner
/// (`strings::common::admitted_regex`).
pub(crate) fn pattern_regex_funded(
    value: &Value,
    fn_name: &str,
    ignore_case: bool,
) -> BuiltinResult<String> {
    match value {
        Value::Object(object) if object.is_class(runmat_types::standard::PATTERN) => {
            let source = pattern_source(object).ok_or_else(|| {
                compat_error(fn_name, format!("{fn_name}: invalid pattern object"))
            })?;
            let mut regex = String::new();
            source.append_regex(&mut regex, fn_name, ignore_case)?;
            Ok(regex)
        }
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            Ok(regex::escape(&scalar_text(value, fn_name)?))
        }
        other => Err(compat_error(
            fn_name,
            format!(
                "{fn_name}: expected text or pattern, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

/// Source text bytes of a text or Pattern value: the estimate a consumer
/// admits before lowering it to expression text.
pub(crate) fn pattern_text_bytes(value: &Value) -> usize {
    match value {
        Value::Object(object) => pattern_source(object).map_or(0, |source| source.text_bytes()),
        Value::String(text) => text.as_str().map_or(0, str::len),
        Value::StringArray(text) => text
            .data()
            .iter()
            .map(|text| text.as_str().map_or(0, str::len))
            .sum(),
        Value::CharArray(array) => array.data().len() * 3,
        _ => 0,
    }
}

pub(crate) fn pattern_object_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    regex: &str,
) -> BuiltinResult<Value> {
    pattern_object_with_source(
        runtime,
        "Regex",
        crate::call::argument_text::copy_str(regex, runtime)?,
    )
}

pub(crate) fn literal_pattern_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    text: TextInput<'_>,
) -> BuiltinResult<Value> {
    let literal = match text {
        TextInput::Borrowed(text) => crate::call::argument_text::copy_str(text, runtime)?,
        TextInput::Owned(text) => text,
    };
    pattern_object_with_source(runtime, "Literal", literal)
}

fn pattern_object_with_source(
    runtime: Option<&crate::context::RuntimeContext>,
    property: &'static str,
    source: Utf8Text,
) -> BuiltinResult<Value> {
    let fields = [(property, Value::String(source.into()))];
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        runmat_types::standard::PATTERN.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?
    .with_owned(Ok)
}

#[cfg(test)]
pub(crate) fn pattern_object(regex: &str) -> Value {
    pattern_object_in_context(None, regex).expect("ordinary test pattern")
}

pub(crate) fn text_items(value: Value, fn_name: &str) -> BuiltinResult<TextList> {
    TextList::from_value(value, fn_name)
}

pub(crate) fn logical_value(
    data: Vec<u8>,
    shape: Vec<usize>,
    fn_name: &str,
) -> BuiltinResult<Value> {
    if data.len() == 1 {
        Ok(Value::Bool(data[0] != 0))
    } else {
        LogicalArray::new(data, shape)
            .map(Value::LogicalArray)
            .map_err(|e| compat_error(fn_name, format!("{fn_name}: {e}")))
    }
}

pub(crate) struct TextList {
    pub(crate) items: Vec<Option<Utf8Text>>,
    pub(crate) shape: Vec<usize>,
}

impl TextList {
    pub(crate) fn from_value(value: Value, fn_name: &str) -> BuiltinResult<Self> {
        match value {
            Value::String(text) => Ok(Self {
                items: vec![missing_to_none(text)],
                shape: vec![1, 1],
            }),
            Value::StringArray(array) => Ok(Self {
                items: array.data().iter().cloned().map(missing_to_none).collect(),
                shape: array.shape().to_vec(),
            }),
            Value::CharArray(array) => {
                let mut items = Vec::with_capacity(array.rows.max(1));
                if array.rows == 0 {
                    return Ok(Self {
                        items,
                        shape: vec![0, 1],
                    });
                }
                for row in 0..array.rows {
                    items.push(Some(Utf8Text::new(decoded_char_row(&array, row, fn_name)?)));
                }
                Ok(Self {
                    items,
                    shape: vec![array.rows, 1],
                })
            }
            Value::Cell(cell) => {
                let mut items = Vec::with_capacity(cell.data().len());
                for value in cell.data() {
                    items.push(match value {
                        Value::String(text) => text.clone().into_text(),
                        Value::StringArray(array) if array.data().len() == 1 => {
                            array.data()[0].clone().into_text()
                        }
                        _ => Some(Utf8Text::new(scalar_text(value, fn_name)?)),
                    });
                }
                Ok(Self {
                    items,
                    shape: cell.shape().to_vec(),
                })
            }
            other => Err(compat_error(
                fn_name,
                format!(
                    "{fn_name}: expected text input, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            )),
        }
    }
}

pub(crate) fn broadcast_shape(
    a: &[usize],
    b: &[usize],
    fn_name: &str,
) -> BuiltinResult<Vec<usize>> {
    matlab_broadcast::broadcast_shapes(fn_name, a, b).map_err(|err| compat_error(fn_name, err))
}

pub(crate) fn broadcast_flat_index(
    linear: usize,
    shape: &[usize],
    source_shape: &[usize],
) -> usize {
    if source_shape.iter().product::<usize>() <= 1 {
        return 0;
    }
    let extended = matlab_broadcast::align_shape(source_shape, shape.len());
    let strides = matlab_broadcast::compute_strides(&extended);
    matlab_broadcast::broadcast_index(linear, shape, &extended, &strides)
}

fn missing_to_none(text: runmat_value::StringElement) -> Option<Utf8Text> {
    text.into_text()
}

fn map_text_pair_preserve(
    value: &Value,
    fn_name: &str,
    map: impl Fn(&str) -> (String, String) + Copy,
) -> BuiltinResult<(Value, Value)> {
    match value {
        Value::String(text) => {
            let Some(text) = text.as_str() else {
                return Ok((
                    Value::String(runmat_value::StringElement::Missing),
                    Value::String(runmat_value::StringElement::Missing),
                ));
            };
            let (first, second) = map(text);
            Ok((Value::string(first), Value::string(second)))
        }
        Value::StringArray(array) => {
            let shape = array.shape().to_vec();
            let mut first = Vec::with_capacity(array.data().len());
            let mut second = Vec::with_capacity(array.data().len());
            for text in array.data() {
                match text.as_str() {
                    Some(text) => {
                        let (a, b) = map(text);
                        first.push(runmat_value::StringElement::text(a));
                        second.push(runmat_value::StringElement::text(b));
                    }
                    None => {
                        first.push(runmat_value::StringElement::Missing);
                        second.push(runmat_value::StringElement::Missing);
                    }
                }
            }
            let first = StringArray::from_elements_unbounded(first, shape.clone())
                .map(Value::StringArray)
                .map_err(|e| compat_error(fn_name, e))?;
            let second = StringArray::from_elements_unbounded(second, shape)
                .map(Value::StringArray)
                .map_err(|e| compat_error(fn_name, e))?;
            Ok((first, second))
        }
        Value::CharArray(array) => {
            let mut first = Vec::with_capacity(array.rows);
            let mut second = Vec::with_capacity(array.rows);
            for row in 0..array.rows {
                let text = decoded_char_row(array, row, fn_name)?;
                let (a, b) = map(&text);
                first.push(a);
                second.push(b);
            }
            Ok((
                char_rows_from_strings(first, fn_name)?,
                char_rows_from_strings(second, fn_name)?,
            ))
        }
        Value::Cell(cell) => {
            let shape = cell.shape().to_vec();
            let mut first = Vec::with_capacity(cell.data().len());
            let mut second = Vec::with_capacity(cell.data().len());
            for value in cell.data() {
                let (a, b) = map_text_pair_preserve(value, fn_name, map)?;
                first.push(a);
                second.push(b);
            }
            Ok((
                make_cell_with_shape(first, shape.clone()).map_err(|e| compat_error(fn_name, e))?,
                make_cell_with_shape(second, shape).map_err(|e| compat_error(fn_name, e))?,
            ))
        }
        other => Err(compat_error(
            fn_name,
            format!(
                "{fn_name}: expected text input, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn strtok_pair(text: &str, delimiters: &str) -> (String, String) {
    let start = text
        .char_indices()
        .find_map(|(idx, ch)| (!delimiters.contains(ch)).then_some(idx))
        .unwrap_or(text.len());
    if start == text.len() {
        return (String::new(), String::new());
    }
    let token_end = text[start..]
        .char_indices()
        .find_map(|(idx, ch)| delimiters.contains(ch).then_some(start + idx))
        .unwrap_or(text.len());
    (
        text[start..token_end].to_string(),
        text[token_end..].to_string(),
    )
}

fn char_rows_from_strings(rows: Vec<String>, fn_name: &str) -> BuiltinResult<Value> {
    let row_count = rows.len();
    let encoded = rows
        .iter()
        .map(|row| encode_utf16_code_units(row))
        .collect::<Vec<_>>();
    let cols = encoded.iter().map(Vec::len).max().unwrap_or(0);
    let mut data = Vec::with_capacity(row_count * cols);
    for mut row in encoded {
        row.resize(cols, Utf16CodeUnit::from_raw(b' ' as u16));
        data.extend(row);
    }
    CharArray::from_code_units(data, row_count, cols)
        .map(Value::CharArray)
        .map_err(|e| compat_error(fn_name, e))
}

pub(crate) fn mat2str_value(
    value: &Value,
    precision: Option<usize>,
    include_class: bool,
) -> BuiltinResult<String> {
    let body = match value {
        Value::Num(n) => format_number(*n, precision),
        Value::Int(i) => i.decimal_string(),
        Value::Bool(b) => {
            if *b {
                "true".into()
            } else {
                "false".into()
            }
        }
        Value::String(text) => match text.as_str() {
            Some(text) => format!("\"{}\"", text.replace('"', "\"\"")),
            None => "missing".to_owned(),
        },
        Value::CharArray(array) if array.rows <= 1 => {
            format!(
                "'{}'",
                decoded_char_row(array, 0, "mat2str")?.replace('\'', "''")
            )
        }
        Value::Tensor(tensor) => tensor_to_matrix_string(tensor, precision),
        // mat2str.html: logical elements are written `true` and `false`
        // (`mat2str([true false])` is `[true false]`).
        Value::LogicalArray(array) if !array.data.is_empty() => {
            let rows = array.shape.first().copied().unwrap_or(array.data.len());
            let cols = array.shape.get(1).copied().unwrap_or(1);
            let text = |v: u8| if v != 0 { "true" } else { "false" }.to_string();
            if array.data.len() == 1 {
                text(array.data[0])
            } else {
                matrix_to_string_with(rows, cols, |index| text(array.data[index]))
            }
        }
        Value::LogicalArray(array) => {
            let rows = array.shape.first().copied().unwrap_or(0);
            let cols = array.shape.get(1).copied().unwrap_or(1);
            matrix_to_string(&[], rows, cols, precision)
        }
        _ => value.to_string(),
    };
    if !include_class {
        return Ok(body);
    }
    Ok(match mat2str_class_name(value) {
        Some(class) => format!("{class}({body})"),
        None => body,
    })
}

fn mat2str_class_name(value: &Value) -> Option<&'static str> {
    match value {
        Value::Num(_) => Some("double"),
        Value::Int(value) => Some(value.class_name()),
        // true and false already name the logical class.
        Value::Bool(_) | Value::LogicalArray(_) => None,
        Value::Tensor(tensor) => Some(tensor.numeric_dtype().class_name()),
        _ => None,
    }
}

fn matrix_to_string(data: &[f64], rows: usize, cols: usize, precision: Option<usize>) -> String {
    matrix_to_string_with(rows, cols, |index| format_number(data[index], precision))
}

fn tensor_to_matrix_string(tensor: &Tensor, precision: Option<usize>) -> String {
    matrix_to_string_with(tensor.rows(), tensor.cols(), |index| {
        let value = tensor
            .numeric_value_at(index)
            .expect("validated tensor storage index");
        match value {
            NumericScalar::F64(value) => format_number(value, precision),
            NumericScalar::F32(value) => format_number(f64::from(value), precision),
            integer => integer
                .into_int_value()
                .expect("non-floating numeric scalar is integer")
                .decimal_string(),
        }
    })
}

fn matrix_to_string_with(
    rows: usize,
    cols: usize,
    mut format_value: impl FnMut(usize) -> String,
) -> String {
    let mut out = String::from("[");
    for row in 0..rows {
        if row > 0 {
            out.push(';');
        }
        for col in 0..cols {
            if col > 0 {
                out.push(' ');
            }
            out.push_str(&format_value(row + col * rows));
        }
    }
    out.push(']');
    out
}

fn format_number(value: f64, precision: Option<usize>) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }
    if value == f64::INFINITY {
        return "Inf".to_string();
    }
    if value == f64::NEG_INFINITY {
        return "-Inf".to_string();
    }
    if value == 0.0 {
        return "0".to_string();
    }
    let digits = precision.unwrap_or(15).max(1);
    let exponent = value.abs().log10().floor() as i32;
    if exponent < -4 || exponent >= digits as i32 {
        let decimals = digits.saturating_sub(1);
        return normalize_scientific(format!("{value:.decimals$e}"));
    }
    let decimals = (digits as i32 - 1 - exponent).max(0) as usize;
    let fixed = trim_decimal(format!("{value:.decimals$}"));
    if fixed
        .parse::<f64>()
        .ok()
        .is_some_and(|rounded| rounded != 0.0 && rounded.abs().log10().floor() >= digits as f64)
    {
        let decimals = digits.saturating_sub(1);
        normalize_scientific(format!("{value:.decimals$e}"))
    } else {
        fixed
    }
}

fn trim_decimal(mut value: String) -> String {
    if value.contains('.') {
        while value.ends_with('0') {
            value.pop();
        }
        if value.ends_with('.') {
            value.pop();
        }
    }
    value
}

fn normalize_scientific(value: String) -> String {
    let Some((mantissa, exponent)) = value.split_once('e') else {
        return value;
    };
    let mantissa = trim_decimal(mantissa.to_string());
    let exponent = exponent.parse::<i32>().unwrap_or(0);
    format!("{mantissa}e{exponent:+03}")
}

fn bytes_from_value(value: &Value, fn_name: &str) -> BuiltinResult<Vec<u8>> {
    match value {
        Value::Tensor(tensor) => (0..tensor.len())
            .map(|index| {
                let value = tensor.numeric_value_at(index).ok_or_else(|| {
                    compat_error(
                        fn_name,
                        format!("{fn_name}: numeric storage is inconsistent"),
                    )
                })?;
                match value {
                    NumericScalar::F64(value) => byte_from_f64(value, fn_name),
                    NumericScalar::F32(value) => byte_from_f64(f64::from(value), fn_name),
                    integer => byte_from_intvalue(
                        &integer
                            .into_int_value()
                            .expect("non-floating numeric scalar is integer"),
                        fn_name,
                    ),
                }
            })
            .collect(),
        Value::Int(i) => Ok(vec![byte_from_intvalue(i, fn_name)?]),
        Value::Num(n) => Ok(vec![byte_from_f64(*n, fn_name)?]),
        Value::CharArray(array) => Ok(decoded_char_row(array, 0, fn_name)?.into_bytes()),
        Value::String(text) => text
            .as_str()
            .map(|text| text.as_bytes().to_vec())
            .ok_or_else(|| compat_error(fn_name, format!("{fn_name}: text must not be missing"))),
        other => Err(compat_error(
            fn_name,
            format!(
                "{fn_name}: expected bytes or text, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn byte_from_intvalue(value: &IntValue, fn_name: &str) -> BuiltinResult<u8> {
    value
        .try_to_u64()
        .filter(|value| *value <= u8::MAX as u64)
        .map(|value| value as u8)
        .ok_or_else(|| {
            compat_error(
                fn_name,
                format!("{fn_name}: byte values must be in the range 0 through 255"),
            )
        })
}

fn byte_from_f64(value: f64, fn_name: &str) -> BuiltinResult<u8> {
    if !value.is_finite() {
        return Err(compat_error(
            fn_name,
            format!("{fn_name}: byte values must be finite"),
        ));
    }
    if !(0.0..=255.0).contains(&value) {
        return Err(compat_error(
            fn_name,
            format!("{fn_name}: byte values must be in the range 0 through 255"),
        ));
    }
    Ok(value.round() as u8)
}

fn decode_bytes(bytes: &[u8], encoding: &str, shape: Vec<usize>) -> BuiltinResult<Value> {
    let encoding = Encoding::for_label(encoding.as_bytes()).ok_or_else(|| {
        compat_error(
            "native2unicode",
            format!("native2unicode: unsupported encoding '{encoding}'"),
        )
    })?;
    let (text, _, _) = encoding.decode(bytes);
    let chars = encode_utf16_code_units(text.as_ref());
    let output = if shape.iter().product::<usize>() == chars.len() {
        CharArray::from_column_major(chars, shape)
    } else {
        Ok(CharArray::new_row(text.as_ref()))
    }
    .map_err(|error| compat_error("native2unicode", error))?;
    Ok(Value::CharArray(output))
}

fn byte_vector_shape(value: &Value, fn_name: &str) -> BuiltinResult<Vec<usize>> {
    let shape = match value {
        Value::Tensor(tensor) => tensor.shape().to_vec(),
        Value::Int(_) | Value::Num(_) => vec![1, 1],
        other => {
            return Err(compat_error(
                fn_name,
                format!(
                    "{fn_name}: expected a numeric byte vector, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ))
        }
    };
    if shape.iter().filter(|&&extent| extent > 1).count() > 1 {
        return Err(compat_error(
            fn_name,
            format!("{fn_name}: byte input must be a vector"),
        ));
    }
    Ok(match shape.as_slice() {
        [] => vec![1, 1],
        [length] => vec![1, *length],
        _ => shape,
    })
}

mod scan;
use self::scan::{scan_size_from_value, sscanf_scan};

#[cfg(test)]
mod tests;
