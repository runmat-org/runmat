//! MATLAB-compatible `isequal` builtin for RunMat.
//!
//! Tests whether all input arrays have the same size and numeric values or recursive content.

use runmat_builtins::{
    BuiltinErrorDescriptor, ISEQUALN_ERROR_INTERNAL, ISEQUALN_ERROR_NOT_ENOUGH_INPUTS,
    ISEQUALN_ERROR_TOO_MANY_OUTPUTS, ISEQUAL_ERROR_INTERNAL, ISEQUAL_ERROR_NOT_ENOUGH_INPUTS,
    ISEQUAL_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_value::{
    CellArray, CharArray, ComplexTensor, LogicalArray, NumericScalar, StringArray, Tensor, Value,
};
use runmat_value::{IntValue, SparseTensor};

use crate::builtins::common::shape::array_shapes_equal;
use crate::{build_runtime_error, RuntimeError};

const BUILTIN_NAME: &str = "isequal";
const ISEQUALN_BUILTIN_NAME: &str = "isequaln";

/// Compares all input values for equality.
///
/// Returns `true` if all inputs have the same size and numeric values or recursive content.
/// Returns `false` otherwise. NaN values are NOT considered equal.
#[runtime_builtin(
    name = "isequal",
    binding_variant = "default",
    builtin_path = "crate::builtins::logical::rel::isequal"
)]
async fn isequal_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    equality_builtin(args, false, BUILTIN_NAME).await
}

/// Compares all input values for equality, treating NaN values as equal.
#[runtime_builtin(
    name = "isequaln",
    binding_variant = "default",
    builtin_path = "crate::builtins::logical::rel::isequal"
)]
async fn isequaln_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    equality_builtin(args, true, ISEQUALN_BUILTIN_NAME).await
}

async fn equality_builtin(
    args: crate::call::BuiltinArguments,
    nan_equal: bool,
    builtin_name: &'static str,
) -> crate::BuiltinResult<Value> {
    let (arity_error, output_error, internal_error) = if nan_equal {
        (
            &ISEQUALN_ERROR_NOT_ENOUGH_INPUTS,
            &ISEQUALN_ERROR_TOO_MANY_OUTPUTS,
            &ISEQUALN_ERROR_INTERNAL,
        )
    } else {
        (
            &ISEQUAL_ERROR_NOT_ENOUGH_INPUTS,
            &ISEQUAL_ERROR_TOO_MANY_OUTPUTS,
            &ISEQUAL_ERROR_INTERNAL,
        )
    };
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(equality_error(builtin_name, output_error));
    }
    if args.len() < 2 {
        return Err(equality_error(builtin_name, arity_error));
    }

    // Gather all values to host if needed
    let mut gathered = Vec::with_capacity(args.len());
    for arg in args {
        gathered.push(gather_value(arg, builtin_name, internal_error).await?);
    }

    // Compare first value against all others
    let first = &gathered[0];
    for other in gathered.iter().skip(1) {
        if !values_equal(first, other, nan_equal) {
            return Ok(Value::Bool(false));
        }
    }

    Ok(Value::Bool(true))
}

async fn gather_value(
    value: Value,
    builtin_name: &'static str,
    internal_error: &'static BuiltinErrorDescriptor,
) -> crate::BuiltinResult<Value> {
    match value {
        Value::Cell(_) | Value::Struct(_) | Value::GpuTensor(_) => {
            crate::dispatcher::gather_if_needed_owned_async(value, None)
                .await
                .map_err(|error| {
                    equality_error_with_detail(builtin_name, internal_error, error.to_string())
                })
        }
        Value::StructArray(records) => {
            crate::dispatcher::gather_if_needed_owned_async(Value::StructArray(records), None).await
        }
        other => Ok(other),
    }
}

/// Compare two values for equality (same size and numeric values or recursive content).
/// This body does not gather GPU input or dispatch user-defined operators.
/// Callers holding a GC guard must admit only pure host values first.
pub(crate) fn values_equal(a: &Value, b: &Value, nan_equal: bool) -> bool {
    if let Some(equal) = super::comparison::graphics_equal(a, b) {
        return equal;
    }
    if let (Value::SparseTensor(left), Value::SparseTensor(right)) = (a, b) {
        return sparse_equal(left, right, nan_equal);
    }
    if let Value::SparseTensor(s) = a {
        if s.is_complex() {
            return sparse_complex_equal(s, b, nan_equal);
        }
    }
    if let Value::SparseTensor(s) = b {
        if s.is_complex() {
            return sparse_complex_equal(s, a, nan_equal);
        }
    }
    if let (Some(a), Some(b)) = (real_numeric_view(a), real_numeric_view(b)) {
        return real_numeric_views_equal(&a, &b, nan_equal);
    }
    if let (Some(real), Value::ComplexTensor(complex)) = (real_numeric_view(a), b) {
        return real_complex_equal(&real, complex, nan_equal);
    }
    if let (Value::ComplexTensor(complex), Some(real)) = (a, real_numeric_view(b)) {
        return real_complex_equal(&real, complex, nan_equal);
    }
    match (a, b) {
        // Complex scalars
        (Value::Complex(ar, ai), Value::Complex(br, bi)) => {
            floats_equal(*ar, *br, nan_equal) && floats_equal(*ai, *bi, nan_equal)
        }
        (a, Value::Complex(br, bi)) if real_numeric_view(a).is_some() => {
            let real = real_numeric_view(a).expect("guarded real numeric value");
            array_shapes_equal(real.shape(), &[1, 1])
                && numeric_scalars_equal(real.value_at(0), NumericScalar::F64(*br), nan_equal)
                && numeric_scalars_equal(
                    NumericScalar::F64(*bi),
                    NumericScalar::F64(0.0),
                    nan_equal,
                )
        }
        (Value::Complex(ar, ai), b) if real_numeric_view(b).is_some() => {
            let real = real_numeric_view(b).expect("guarded real numeric value");
            array_shapes_equal(real.shape(), &[1, 1])
                && numeric_scalars_equal(NumericScalar::F64(*ar), real.value_at(0), nan_equal)
                && numeric_scalars_equal(
                    NumericScalar::F64(*ai),
                    NumericScalar::F64(0.0),
                    nan_equal,
                )
        }

        // Complex tensors
        (Value::ComplexTensor(a), Value::ComplexTensor(b)) => {
            complex_tensors_equal(a, b, nan_equal)
        }
        (Value::Complex(real, imag), Value::ComplexTensor(tensor))
        | (Value::ComplexTensor(tensor), Value::Complex(real, imag)) => {
            complex_scalar_tensor_equal(*real, *imag, tensor, nan_equal)
        }

        (Value::Closure(x), Value::Closure(y)) => {
            x.instance_id() == y.instance_id()
                || (x.source_role == runmat_types::FunctionSourceRole::Nested
                    && y.source_role == x.source_role
                    && x.lexical_environment.is_some()
                    && x.lexical_environment == y.lexical_environment
                    && x.function_name == y.function_name
                    && x.binding == y.binding)
        }
        (Value::FunctionHandle(x), Value::FunctionHandle(y))
        | (Value::ExternalFunctionHandle(x), Value::ExternalFunctionHandle(y))
        | (Value::MethodFunctionHandle(x), Value::MethodFunctionHandle(y)) => x == y,
        (Value::BoundFunctionHandle(x), Value::BoundFunctionHandle(y)) => x == y,
        (Value::Object(x), Value::Object(y))
            if x.is_class(runmat_types::standard::DICTIONARY)
                && y.is_class(runmat_types::standard::DICTIONARY) =>
        {
            crate::builtins::table::dictionaries_equal(x, y, |left, right| {
                values_equal(left, right, nan_equal)
            })
        }
        (Value::CharArray(chars), Value::String(text))
        | (Value::String(text), Value::CharArray(chars)) => {
            text.as_str().is_some_and(|s| char_row_matches(chars, s))
        }
        (Value::CharArray(chars), Value::StringArray(text))
        | (Value::StringArray(text), Value::CharArray(chars)) => {
            array_shapes_equal(&text.shape, &[1, 1])
                && text
                    .data()
                    .first()
                    .and_then(|x| x.as_str())
                    .is_some_and(|s| char_row_matches(chars, s))
        }
        (category @ Value::Object(object), text) | (text, category @ Value::Object(object))
            if crate::builtins::table::is_categorical_operand(category)
                && matches!(
                    text,
                    Value::Cell(_) | Value::CharArray(_) | Value::String(_) | Value::StringArray(_)
                ) =>
        {
            let Ok(view) = crate::builtins::table::categorical_label_view(object) else {
                return false;
            };
            let shape: &[usize] = match text {
                Value::Cell(c) => &c.shape,
                Value::StringArray(a) => &a.shape,
                _ => &[1, 1],
            };
            array_shapes_equal(view.shape(), shape)
                && (0..view.len()).all(|i| {
                    let Ok(Some(label)) = view.observation_label_at(i) else {
                        return false;
                    };
                    match text {
                        Value::String(x) => x.as_str() == Some(label),
                        Value::StringArray(x) => x.data()[i].as_str() == Some(label),
                        Value::CharArray(x) => char_row_matches(x, label),
                        Value::Cell(x) => {
                            matches!(&x.data()[i],Value::CharArray(c) if char_row_matches(c,label))
                        }
                        _ => false,
                    }
                })
        }
        // Strings
        (Value::String(a), Value::String(b)) => string_elements_equal(a, b, nan_equal),
        (Value::StringArray(a), Value::StringArray(b)) => string_arrays_equal(a, b, nan_equal),
        (Value::String(a), Value::StringArray(b)) => {
            array_shapes_equal(&b.shape, &[1, 1])
                && b.data().len() == 1
                && string_elements_equal(&b.data()[0], a, nan_equal)
        }
        (Value::StringArray(a), Value::String(b)) => {
            array_shapes_equal(&a.shape, &[1, 1])
                && a.data().len() == 1
                && string_elements_equal(&a.data()[0], b, nan_equal)
        }

        // Cells
        (Value::Cell(a), Value::Cell(b)) => {
            array_shapes_equal(&a.shape, &b.shape) && cells_equal(a, b, nan_equal)
        }

        // Structs
        (Value::Struct(a), Value::Struct(b)) => structs_equal(a, b, nan_equal),
        (Value::StructArray(a), Value::StructArray(b)) => {
            array_shapes_equal(a.shape(), b.shape())
                && equal_structure_fields(
                    a.field_names().map(|name| (name, a.field_values(name))),
                    b.field_names().len(),
                    |name| b.field_values(name),
                    |left, right| {
                        left.is_some_and(|left| {
                            equal_sequence(left, right, |left, right| {
                                values_equal(left, right, nan_equal)
                            })
                        })
                    },
                )
        }

        (Value::HandleObject(a), Value::HandleObject(b)) => same_live_builtin_handle(a, b),

        // Object arrays of one class compare element by element; each element
        // uses its class's scalar comparison above.
        (Value::ObjectArray(a), Value::ObjectArray(b)) => {
            a.class_name() == b.class_name()
                && array_shapes_equal(a.shape(), b.shape())
                && a.data()
                    .iter()
                    .zip(b.data().iter())
                    .all(|(left, right)| values_equal(left, right, nan_equal))
        }

        (Value::Object(a), Value::Object(b))
            if a.is_class(runmat_types::standard::BUILD_TASK_SKIP_REASON) =>
        {
            task_skip_reason_member(a)
                .zip(task_skip_reason_member(b))
                .is_some_and(|(a, b)| a == b)
        }

        // Enumeration members are singletons: two values are equal when they
        // name the same member of the same class.
        (Value::Object(a), Value::Object(b))
            if crate::object::resolve::enumeration_member_name(a).is_some()
                && crate::object::resolve::enumeration_member_name(b).is_some() =>
        {
            a.class_name() == b.class_name()
                && crate::object::resolve::enumeration_member_name(a)
                    == crate::object::resolve::enumeration_member_name(b)
        }

        (Value::Object(a), Value::Object(b)) if crate::builtins::table::is_tabular_object(a) => {
            use crate::builtins::table::{
                table_height, table_variable_names_from_object, table_variables_ref,
            };
            if a.class_name() != b.class_name() {
                return false;
            }
            let (Ok(ha), Ok(hb), Ok(names), Ok(other), Ok(left), Ok(right)) = (
                table_height(a),
                table_height(b),
                table_variable_names_from_object(a),
                table_variable_names_from_object(b),
                table_variables_ref(a),
                table_variables_ref(b),
            ) else {
                return false;
            };
            ha == hb
                && names == other
                && match (a.property("Properties"), b.property("Properties")) {
                    (Some(x), Some(y)) => values_equal(x, y, nan_equal),
                    (None, None) => true,
                    _ => false,
                }
                && names.iter().all(|key| {
                    let x = left.and_then(|vars| vars.fields.get(key.as_str()));
                    let y = right.and_then(|vars| vars.fields.get(key.as_str()));
                    x.zip(y).is_some_and(|(x, y)| values_equal(x, y, nan_equal))
                })
        }

        (left @ Value::Object(a), right @ Value::Object(b))
            if crate::builtins::table::is_categorical_operand(left)
                && crate::builtins::table::is_categorical_operand(right) =>
        {
            crate::builtins::table::categorical_values_equal(a, b, nan_equal)
        }

        // duration values are equal when they hold the same elapsed times; the
        // display Format does not take part (duration.html, isequal.html).
        (a @ Value::Object(_), b @ Value::Object(_))
            if crate::builtins::duration::is_duration_object(a)
                && crate::builtins::duration::is_duration_object(b) =>
        {
            use crate::builtins::duration::duration_tensor_from_duration_value;
            match (
                duration_tensor_from_duration_value(a),
                duration_tensor_from_duration_value(b),
            ) {
                (Ok(a), Ok(b)) => real_numeric_views_equal(
                    &RealNumericView::Tensor(&a),
                    &RealNumericView::Tensor(&b),
                    nan_equal,
                ),
                _ => false,
            }
        }

        // calendarDuration values are equal when their month and day/time
        // components match element by element (calendarDuration.html).
        (a @ Value::Object(_), b @ Value::Object(_))
            if crate::builtins::datetime::is_calendar_duration_object(a)
                && crate::builtins::datetime::is_calendar_duration_object(b) =>
        {
            use crate::builtins::datetime::Interval;
            match (Interval::read(a), Interval::read(b)) {
                (Ok(a), Ok(b)) => {
                    a.method == b.method
                        && real_numeric_views_equal(
                            &RealNumericView::Tensor(&a.months),
                            &RealNumericView::Tensor(&b.months),
                            nan_equal,
                        )
                        && real_numeric_views_equal(
                            &RealNumericView::Tensor(&a.days),
                            &RealNumericView::Tensor(&b.days),
                            nan_equal,
                        )
                        && (0..a.days.len()).all(|i| {
                            a.elapsed(i) == b.elapsed(i)
                                || (nan_equal && a.elapsed(i).is_nan() && b.elapsed(i).is_nan())
                        })
                }
                _ => false,
            }
        }

        (a @ Value::Object(left), b @ Value::Object(right))
            if crate::builtins::datetime::is_datetime_object(a)
                && crate::builtins::datetime::is_datetime_object(b) =>
        {
            use crate::builtins::datetime::serials_from_datetime_value;
            use runmat_value::zoned_datetime::ZonedArray;
            match (
                ZonedArray::from_object(left),
                ZonedArray::from_object(right),
            ) {
                (Ok(Some(x)), Ok(Some(y))) => {
                    return x.shape() == y.shape()
                        && (0..x.len()).all(|i| match (x.at(i), y.at(i)) {
                            (Ok(Some(a)), Ok(Some(b))) => a == b,
                            (Ok(None), Ok(None)) => nan_equal,
                            _ => false,
                        });
                }
                (Ok(None), Ok(None)) => {}
                _ => return false,
            }
            match (
                serials_from_datetime_value(a),
                serials_from_datetime_value(b),
            ) {
                (Ok(a), Ok(b)) => real_numeric_views_equal(
                    &RealNumericView::Tensor(&a),
                    &RealNumericView::Tensor(&b),
                    nan_equal,
                ),
                _ => false,
            }
        }

        // Different types are not equal
        _ => false,
    }
}

/// Build results carry an immutable builtin enumeration member as an ordinary
/// object value. Compare the declared member rather than the object payload's
/// storage identity. Selected source classes and other objects have their own
/// comparison contracts.
fn task_skip_reason_member(object: &runmat_value::ObjectInstance) -> Option<&str> {
    use runmat_types::standard::{BUILD_TASK_SKIP_REASON, BUILD_TASK_SKIP_REASON_MEMBERS};
    if !object.is_class(BUILD_TASK_SKIP_REASON)
        || object.selected_class().is_some()
        || object.has_native_payload()
        || object.dynamic_property_count() != 0
        || object.property_count() != 1
    {
        return None;
    }
    crate::object::resolve::enumeration_member_name(object)
        .filter(|member| BUILD_TASK_SKIP_REASON_MEMBERS.contains(member))
}

/// Copies of a live ordinary built-in handle refer to the same object.
/// Comparing stored properties of distinct objects needs a separate route.
fn same_live_builtin_handle(a: &runmat_value::HandleRef, b: &runmat_value::HandleRef) -> bool {
    if !a.valid
        || !b.valid
        || a.target != b.target
        || a.class_name != b.class_name
        || a.class_name == runmat_types::standard::HTML_VIEWER
    {
        return false;
    }
    runmat_gc::gc_with_value(&a.target, |target| {
        matches!(target, Value::Object(object)
            if object.class_name() == a.class_name.as_identity()
                && crate::object_handle_flag_valid(object)
                && object.selected_class().is_none()
                && object.graphics_receiver().is_none()
                && !object.has_native_payload()
                && object.dynamic_property_count() == 0)
    })
    .unwrap_or(false)
}

enum RealNumericView<'a> {
    Scalar(NumericScalar),
    Tensor(&'a Tensor),
    Logical(&'a LogicalArray),
    Char(&'a CharArray),
    Sparse(&'a SparseTensor, [usize; 2]),
}

impl RealNumericView<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Scalar(_) => &[1, 1],
            Self::Tensor(value) => value.shape(),
            Self::Logical(value) => value.shape.as_slice(),
            Self::Char(value) => value.shape.as_slice(),
            Self::Sparse(_, shape) => shape,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::Tensor(value) => value.len(),
            Self::Logical(value) => value.data.len(),
            Self::Char(value) => value.data().len(),
            Self::Sparse(value, _) => value.rows.saturating_mul(value.cols),
        }
    }

    fn value_at(&self, index: usize) -> NumericScalar {
        match self {
            Self::Scalar(value) => *value,
            Self::Tensor(value) => value
                .numeric_value_at(index)
                .expect("numeric view index validated by length"),
            Self::Logical(value) => NumericScalar::U8(u8::from(value.data[index] != 0)),
            Self::Char(value) => NumericScalar::U32(u32::from(value.data()[index].raw())),
            Self::Sparse(value, _) => sparse_numeric_value_at(value, index),
        }
    }
}

fn real_numeric_view(value: &Value) -> Option<RealNumericView<'_>> {
    match value {
        Value::Num(value) => Some(RealNumericView::Scalar(NumericScalar::F64(*value))),
        Value::Int(value) => Some(RealNumericView::Scalar(NumericScalar::from(value.clone()))),
        Value::Bool(value) => Some(RealNumericView::Scalar(NumericScalar::U8(u8::from(*value)))),
        Value::Tensor(value) => Some(RealNumericView::Tensor(value)),
        Value::LogicalArray(value) => Some(RealNumericView::Logical(value)),
        Value::CharArray(value) => Some(RealNumericView::Char(value)),
        Value::SparseTensor(value) if !value.is_complex() => {
            Some(RealNumericView::Sparse(value, [value.rows, value.cols]))
        }
        _ => None,
    }
}

type Components = (NumericScalar, NumericScalar);
const ZERO: NumericScalar = NumericScalar::F64(0.0);

fn sparse_components(s: &SparseTensor, index: usize) -> Components {
    if let Some(z) = s.complex_value_at(index) {
        (NumericScalar::F64(z.0), NumericScalar::F64(z.1))
    } else {
        (
            s.numeric_value_at(index).expect("validated sparse entry"),
            ZERO,
        )
    }
}

fn components_equal(a: Components, b: Components, nan_equal: bool) -> bool {
    numeric_scalars_equal(a.0, b.0, nan_equal) && numeric_scalars_equal(a.1, b.1, nan_equal)
}

// Merge stored coordinates. Explicit zeros and absent coordinates compare
// equally without visiting every implicit zero in a large sparse array.
fn sparse_equal(a: &SparseTensor, b: &SparseTensor, nan_equal: bool) -> bool {
    if a.shape() != b.shape() {
        return false;
    }
    for col in 0..a.cols {
        let mut left = (a.col_ptrs[col]..a.col_ptrs[col + 1]).peekable();
        let mut right = (b.col_ptrs[col]..b.col_ptrs[col + 1]).peekable();
        while left.peek().is_some() || right.peek().is_some() {
            let i = left.peek().map_or(usize::MAX, |&k| a.row_indices[k]);
            let j = right.peek().map_or(usize::MAX, |&k| b.row_indices[k]);
            let x = if i <= j {
                sparse_components(a, left.next().unwrap())
            } else {
                (ZERO, ZERO)
            };
            let y = if j <= i {
                sparse_components(b, right.next().unwrap())
            } else {
                (ZERO, ZERO)
            };
            if !components_equal(x, y, nan_equal) {
                return false;
            }
        }
    }
    true
}

fn sparse_complex_equal(s: &SparseTensor, other: &Value, nan_equal: bool) -> bool {
    let shape = [s.rows, s.cols];
    let real = real_numeric_view(other);
    let other_shape = match other {
        Value::Complex(_, _) => &[1, 1][..],
        Value::ComplexTensor(t) => t.shape(),
        _ => match real.as_ref() {
            Some(v) => v.shape(),
            None => return false,
        },
    };
    if !array_shapes_equal(&shape, other_shape) {
        return false;
    }
    for col in 0..s.cols {
        let mut k = s.col_ptrs[col];
        for row in 0..s.rows {
            let i = col * s.rows + row;
            let a = if k < s.col_ptrs[col + 1] && s.row_indices[k] == row {
                k += 1;
                sparse_components(s, k - 1)
            } else {
                (ZERO, ZERO)
            };
            let b = match other {
                Value::Complex(x, y) => (NumericScalar::F64(*x), NumericScalar::F64(*y)),
                Value::ComplexTensor(t) => t.numeric_value_at(i).expect("matching tensor shape"),
                _ => (real.as_ref().unwrap().value_at(i), ZERO),
            };
            if !components_equal(a, b, nan_equal) {
                return false;
            }
        }
    }
    true
}

fn sparse_numeric_value_at(value: &SparseTensor, index: usize) -> NumericScalar {
    let row = index % value.rows.max(1);
    let col = index / value.rows.max(1);
    let start = value.col_ptrs.get(col).copied().unwrap_or(0);
    let end = value.col_ptrs.get(col + 1).copied().unwrap_or(start);
    match value.row_indices[start..end].binary_search(&row) {
        Ok(offset) => value
            .numeric_value_at(start + offset)
            .expect("validated sparse stored index"),
        Err(_) => NumericScalar::F64(0.0),
    }
}

fn real_complex_equal(
    real: &RealNumericView<'_>,
    complex: &ComplexTensor,
    nan_equal: bool,
) -> bool {
    if !array_shapes_equal(real.shape(), complex.shape()) || real.len() != complex.len() {
        return false;
    }
    (0..real.len()).all(|index| {
        let (complex_real, complex_imag) = complex
            .numeric_value_at(index)
            .expect("complex tensor index validated by length");
        numeric_scalars_equal(real.value_at(index), complex_real, nan_equal)
            && numeric_scalars_equal(complex_imag, NumericScalar::F64(0.0), nan_equal)
    })
}

fn real_numeric_views_equal(
    a: &RealNumericView<'_>,
    b: &RealNumericView<'_>,
    nan_equal: bool,
) -> bool {
    if !array_shapes_equal(a.shape(), b.shape()) || a.len() != b.len() {
        return false;
    }
    (0..a.len()).all(|index| numeric_scalars_equal(a.value_at(index), b.value_at(index), nan_equal))
}

fn floats_equal(a: f64, b: f64, nan_equal: bool) -> bool {
    a == b || (nan_equal && a.is_nan() && b.is_nan())
}

fn numeric_scalars_equal(a: NumericScalar, b: NumericScalar, nan_equal: bool) -> bool {
    match (a.into_int_value(), b.into_int_value()) {
        (Some(a), Some(b)) => {
            return crate::builtins::logical::rel::integer_comparison::compare_integer_values(a, b)
                == std::cmp::Ordering::Equal;
        }
        (Some(a), None) => return integer_equals_float(a, b),
        (None, Some(b)) => return integer_equals_float(b, a),
        (None, None) => {}
    }
    match (a, b) {
        (NumericScalar::F64(a), NumericScalar::F64(b)) => floats_equal(a, b, nan_equal),
        (NumericScalar::F32(a), NumericScalar::F32(b)) => {
            a == b || (nan_equal && a.is_nan() && b.is_nan())
        }
        (NumericScalar::F64(a), NumericScalar::F32(b)) => floats_equal(a, f64::from(b), nan_equal),
        (NumericScalar::F32(a), NumericScalar::F64(b)) => floats_equal(f64::from(a), b, nan_equal),
        _ => unreachable!("integer cases returned above"),
    }
}

fn integer_equals_float(integer: IntValue, float: NumericScalar) -> bool {
    let float = match float {
        NumericScalar::F64(value) => value,
        NumericScalar::F32(value) => f64::from(value),
        _ => unreachable!("integer argument separated before mixed comparison"),
    };
    crate::builtins::logical::rel::integer_comparison::integer_f64_order(integer, float)
        == Some(std::cmp::Ordering::Equal)
}

fn complex_tensors_equal(a: &ComplexTensor, b: &ComplexTensor, nan_equal: bool) -> bool {
    if !array_shapes_equal(a.shape(), b.shape()) || a.len() != b.len() {
        return false;
    }
    (0..a.len()).all(|index| {
        let (ar, ai) = a
            .numeric_value_at(index)
            .expect("complex tensor index validated by length");
        let (br, bi) = b
            .numeric_value_at(index)
            .expect("complex tensor index validated by length");
        numeric_scalars_equal(ar, br, nan_equal) && numeric_scalars_equal(ai, bi, nan_equal)
    })
}

fn complex_scalar_tensor_equal(
    real: f64,
    imag: f64,
    tensor: &ComplexTensor,
    nan_equal: bool,
) -> bool {
    if !array_shapes_equal(tensor.shape(), &[1, 1]) || tensor.len() != 1 {
        return false;
    }
    let (tensor_real, tensor_imag) = tensor
        .numeric_value_at(0)
        .expect("scalar complex tensor index validated by length");
    numeric_scalars_equal(NumericScalar::F64(real), tensor_real, nan_equal)
        && numeric_scalars_equal(NumericScalar::F64(imag), tensor_imag, nan_equal)
}

fn char_row_matches(chars: &runmat_value::CharArray, text: &str) -> bool {
    chars.is_text_row()
        && chars
            .data()
            .iter()
            .map(|unit| unit.raw())
            .eq(text.encode_utf16())
}

fn string_elements_equal(
    a: &runmat_value::StringElement,
    b: &runmat_value::StringElement,
    nan_equal: bool,
) -> bool {
    match (a.as_str(), b.as_str()) {
        (Some(a), Some(b)) => a == b,
        (None, None) => nan_equal,
        _ => false,
    }
}

fn string_arrays_equal(a: &StringArray, b: &StringArray, nan_equal: bool) -> bool {
    if !array_shapes_equal(&a.shape, &b.shape) {
        return false;
    }
    a.data().len() == b.data().len()
        && a.data()
            .iter()
            .zip(b.data())
            .all(|(a, b)| string_elements_equal(a, b, nan_equal))
}

fn cells_equal(a: &CellArray, b: &CellArray, nan_equal: bool) -> bool {
    equal_sequence(a.data(), b.data(), |left, right| {
        values_equal(left, right, nan_equal)
    })
}

pub(crate) fn equal_sequence<L, R>(
    left: &[L],
    right: &[R],
    mut compare: impl FnMut(&L, &R) -> bool,
) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| compare(left, right))
}

/// Structure field names are exact but insertion order is not meaningful.
pub(crate) fn equal_structure_fields<'a, L, R>(
    mut left: impl ExactSizeIterator<Item = (&'a str, L)>,
    right_len: usize,
    mut lookup: impl FnMut(&str) -> Option<R>,
    mut compare: impl FnMut(L, R) -> bool,
) -> bool {
    left.len() == right_len
        && left.all(|(name, value)| lookup(name).is_some_and(|found| compare(value, found)))
}

fn structs_equal(
    a: &runmat_value::StructValue,
    b: &runmat_value::StructValue,
    nan_equal: bool,
) -> bool {
    equal_structure_fields(
        a.fields.iter(),
        b.fields.len(),
        |name| b.fields.get(name),
        |left, right| values_equal(left, right, nan_equal),
    )
}

fn equality_error(
    builtin_name: &'static str,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin(builtin_name);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn equality_error_with_detail(
    builtin_name: &'static str,
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let message = format!("{}: {}", error.message, detail.as_ref());
    let mut builder = build_runtime_error(message).with_builtin(builtin_name);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
#[path = "isequal/tests.rs"]
pub(crate) mod tests;
