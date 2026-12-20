//! MATLAB-compatible `issymmetric` builtin with GPU-aware semantics for RunMat.

use runmat_accelerate_api::{GpuTensorHandle, ProviderSymmetryKind};
use runmat_builtins::BuiltinErrorDescriptor;

#[cfg(test)]
use runmat_builtins::ISSYMMETRIC_DESCRIPTOR;
use runmat_builtins::{
    ISSYMMETRIC_ERROR_INTERNAL, ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
    ISSYMMETRIC_ERROR_INVALID_INPUT, ISSYMMETRIC_FLAG_ALIAS_EXTENSION,
    ISSYMMETRIC_INTEGER_INPUT_EXTENSION, ISSYMMETRIC_TOLERANCE_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{ComplexTensor, IntegerStorage, LogicalArray, NumericScalar, Tensor, Value};

use super::kernel_error::{StructureKernelError, StructureKernelResult};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::builtins::common::{gpu_helpers, tensor};
use crate::builtins::math::linalg::structure::integer_symmetry;
#[cfg(test)]
use crate::builtins::math::linalg::type_resolvers::logical_scalar_type;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "issymmetric";

#[runmat_macros::register_gpu_spec(
    builtin_path = "crate::builtins::math::linalg::structure::issymmetric"
)]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "issymmetric",
    op_kind: GpuOpKind::Custom("structure_analysis"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("issymmetric")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Providers may supply a symmetry predicate hook; otherwise the runtime gathers the tensor and evaluates on the host.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::linalg::structure::issymmetric"
)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "issymmetric",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Returns a host logical scalar and acts as a fusion sink.",
};

fn issymmetric_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn issymmetric_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    issymmetric_error_with_message(format!("{}: {}", error.message, detail.as_ref()), error)
}

#[runtime_builtin(
    name = "issymmetric",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::structure::issymmetric"
)]
async fn issymmetric_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if value_has_integer_storage(&value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ISSYMMETRIC_INTEGER_INPUT_EXTENSION,
            NAME,
        )?;
    }
    if rest.iter().any(is_tolerance_argument) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ISSYMMETRIC_TOLERANCE_EXTENSION,
            NAME,
        )?;
    }
    if rest.iter().any(is_flag_alias_argument) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ISSYMMETRIC_FLAG_ALIAS_EXTENSION,
            NAME,
        )?;
    }
    let (mode, tol) = parse_optional_args(rest.view())?;
    crate::builtins::common::validation::reject_typed_complex_integer(&value, "issymmetric")?;
    match value {
        Value::SparseTensor(s) => Ok(Value::Bool(super::sparse_symmetry::check(
            &s,
            false,
            matches!(mode, SymmetryMode::Skew),
            tol,
        ))),
        Value::GpuTensor(handle) => issymmetric_gpu(handle, mode, tol).await,
        other => {
            let matrix = MatrixInput::from_value(other).await?;
            let result = evaluate_matrix(matrix, mode, tol);
            Ok(Value::Bool(result))
        }
    }
}

fn is_tolerance_argument(value: &Value) -> bool {
    matches!(
        value,
        Value::Num(_)
            | Value::Int(_)
            | Value::Bool(_)
            | Value::Tensor(_)
            | Value::LogicalArray(_)
            | Value::GpuTensor(_)
    )
}

fn is_flag_alias_argument(value: &Value) -> bool {
    let text = match value {
        Value::String(value) => value.as_str(),
        Value::StringArray(value) if value.data().len() == 1 && !value.data()[0].is_missing() => {
            value.data()[0].as_str()
        }
        _ => None,
    };
    text.is_some_and(|value| value.trim().eq_ignore_ascii_case("symmetric"))
        || matches!(value, Value::CharArray(value) if value.rows == 1 && {
            let equals=|expected:&str|{let mut units=value.data().iter().map(|u|u.raw());while units.clone().next().is_some_and(|u|char::from_u32(u32::from(u)).is_some_and(char::is_whitespace)){units.next();}while units.clone().next_back().is_some_and(|u|char::from_u32(u32::from(u)).is_some_and(char::is_whitespace)){units.next_back();}units.map(|u|if (65..=90).contains(&u){u+32}else{u}).eq(expected.encode_utf16())};
            equals("symmetric")
        })
}

fn value_has_integer_storage(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(value) if value.integer_storage().is_some())
        || matches!(value, Value::ComplexTensor(value) if value.integer_storage().is_some())
        || matches!(value, Value::SparseTensor(value) if value.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

async fn issymmetric_gpu(
    handle: GpuTensorHandle,
    mode: SymmetryMode,
    tol: f64,
) -> BuiltinResult<Value> {
    gpu_helpers::require_resident_compute_owner(&handle, || {
        issymmetric_error_with_detail(
            &ISSYMMETRIC_ERROR_INTERNAL,
            "no acceleration provider owns the input",
        )
    })?;
    if let Some(provider) = gpu_helpers::exact_provider_for_handle(&handle) {
        let _residency = gpu_helpers::ResidencyRestoreGuard::new(&handle);
        let kind = match mode {
            SymmetryMode::Symmetric => ProviderSymmetryKind::Symmetric,
            SymmetryMode::Skew => ProviderSymmetryKind::Skew,
        };
        match provider.issymmetric(&handle, kind, tol) {
            Ok(flag) => {
                return Ok(Value::Bool(flag));
            }
            Err(err)
                if crate::builtins::common::gpu_helpers::provider_hook_allows_host_fallback(
                    &err,
                ) =>
            {
                log::debug!("issymmetric: provider hook unavailable, falling back to host: {err}");
            }
            Err(err) => {
                return Err(super::kernel_error::with_provider_source(
                    issymmetric_error_with_detail(&ISSYMMETRIC_ERROR_INTERNAL, err.to_string()),
                    runmat_accelerate_api::ProviderExecutionError::from(err),
                ))
            }
        }
    }
    let owner = gpu_helpers::exact_provider_for_handle(&handle).ok_or_else(|| {
        issymmetric_error_with_detail(
            &ISSYMMETRIC_ERROR_INTERNAL,
            "no acceleration provider owns the input",
        )
    })?;
    let host = gpu_helpers::download_value_preserving_residency_async(owner, &handle).await?;
    let matrix = MatrixInput::from_value(host).await?;
    let result = evaluate_matrix(matrix, mode, tol);
    Ok(Value::Bool(result))
}

#[derive(Clone, Copy)]
enum SymmetryMode {
    Symmetric,
    Skew,
}

struct MatrixInput {
    data: MatrixData,
    rows: usize,
    cols: usize,
}

enum MatrixData {
    Real(Tensor),
    Complex(ComplexTensor),
}

impl MatrixData {
    fn shape(&self) -> &[usize] {
        match self {
            MatrixData::Real(t) => t.shape(),
            MatrixData::Complex(t) => t.shape(),
        }
    }
}

impl MatrixInput {
    async fn from_value(value: Value) -> BuiltinResult<Self> {
        let data = match value {
            Value::Tensor(tensor) => MatrixData::Real(tensor),
            Value::LogicalArray(logical) => {
                let tensor = logical_to_tensor(&logical)?;
                MatrixData::Real(tensor)
            }
            Value::GpuTensor(handle) => {
                let tensor = gpu_helpers::gather_tensor_async(&handle).await?;
                MatrixData::Real(tensor)
            }
            Value::ComplexTensor(tensor) => MatrixData::Complex(tensor),
            Value::Complex(re, im) => {
                let tensor = ComplexTensor::new(vec![(re, im)], vec![1, 1])
                    .map_err(|e| issymmetric_error_with_detail(&ISSYMMETRIC_ERROR_INTERNAL, e))?;
                MatrixData::Complex(tensor)
            }
            Value::Num(_) | Value::Int(_) | Value::Bool(_) => {
                let tensor = value_into_tensor_for(value)?;
                MatrixData::Real(tensor)
            }
            other => {
                return Err(issymmetric_error_with_detail(
                    &ISSYMMETRIC_ERROR_INVALID_INPUT,
                    format!(
                        "unsupported input type {}; expected numeric or logical matrix",
                        crate::value_text!(other)
                    ),
                ));
            }
        };

        let shape = data.shape();
        let (rows, cols) = matrix_dimensions_for(shape)?;
        Ok(Self { data, rows, cols })
    }
}

fn evaluate_matrix(matrix: MatrixInput, mode: SymmetryMode, tol: f64) -> bool {
    if matrix.rows != matrix.cols {
        return false;
    }
    match matrix.data {
        MatrixData::Real(tensor) => is_symmetric_real(&tensor, mode, tol),
        MatrixData::Complex(tensor) => is_symmetric_complex(&tensor, mode, tol),
    }
}

fn parse_optional_args(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(SymmetryMode, f64)> {
    if args.len() > 2 {
        return Err(issymmetric_error_with_detail(
            &ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
            "too many input arguments",
        ));
    }

    let mut mode = SymmetryMode::Symmetric;
    let mut mode_set = false;
    let mut tol: Option<f64> = None;

    for arg in args {
        if let Some(flag) = parse_mode_flag(arg)? {
            if mode_set {
                return Err(issymmetric_error_with_detail(
                    &ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
                    "duplicate symmetry flag",
                ));
            }
            mode = flag;
            mode_set = true;
            continue;
        }

        if tol.is_some() {
            return Err(issymmetric_error_with_detail(
                &ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
                "tolerance specified more than once",
            ));
        }

        let local = parse_single_tolerance(arg)?;
        tol = Some(local);
    }

    Ok((mode, tol.unwrap_or(0.0)))
}

fn parse_mode_flag(value: &Value) -> BuiltinResult<Option<SymmetryMode>> {
    let text = match value {
        Value::String(s) => s.as_str().map(str::to_owned),
        Value::StringArray(sa) if sa.data().len() == 1 && !sa.data()[0].is_missing() => {
            sa.data()[0].as_str().map(str::to_owned)
        }
        Value::CharArray(ca) if ca.rows == 1 => Some(
            runmat_value::decode_utf16_code_units(ca.data()).map_err(|source| {
                let mut error = issymmetric_error_with_detail(
                    &ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
                    source.to_string(),
                );
                error.source = Some(Box::new(source));
                error
            })?,
        ),
        _ => None,
    };

    let Some(raw) = text else {
        return Ok(None);
    };

    let lowered = raw.trim().to_ascii_lowercase();
    match lowered.as_str() {
        "skew" => Ok(Some(SymmetryMode::Skew)),
        "nonskew" | "symmetric" => Ok(Some(SymmetryMode::Symmetric)),
        other => Err(issymmetric_error_with_detail(
            &ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
            format!("unknown flag '{other}'"),
        )),
    }
}

fn parse_single_tolerance(arg: &Value) -> BuiltinResult<f64> {
    let value = parse_tolerance_value(arg)?;
    Ok(value)
}

fn parse_tolerance_value(value: &Value) -> BuiltinResult<f64> {
    let raw = match value {
        Value::Num(n) => *n,
        Value::Int(i) => i.to_f64(),
        Value::Tensor(t) if tensor::is_scalar_tensor(t) => scalar_tensor_f64(t),
        Value::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Value::LogicalArray(l) if l.len() == 1 => {
            if l.data[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
        other => {
            return Err(issymmetric_error_with_detail(
                &ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
                format!(
                    "tolerance must be a real scalar, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ))
        }
    };
    if !raw.is_finite() {
        return Err(issymmetric_error_with_detail(
            &ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
            "tolerance must be finite",
        ));
    }
    if raw < 0.0 {
        return Err(issymmetric_error_with_detail(
            &ISSYMMETRIC_ERROR_INVALID_ARGUMENT,
            "tolerance must be >= 0",
        ));
    }
    Ok(raw)
}

fn scalar_tensor_f64(tensor: &Tensor) -> f64 {
    if let Some(integer) = tensor
        .integer_storage()
        .and_then(|storage| storage.value_at(0))
    {
        return integer.to_f64();
    }
    tensor::tensor_value_f64(tensor, 0)
}

fn matrix_dimensions_for(shape: &[usize]) -> StructureKernelResult<(usize, usize)> {
    match shape.len() {
        0 => Ok((1, 1)),
        1 => Ok((shape[0], 1)),
        _ => {
            if shape.len() > 2 && shape.iter().skip(2).any(|&dim| dim != 1) {
                Err(StructureKernelError::detail(
                    NAME,
                    &ISSYMMETRIC_ERROR_INVALID_INPUT,
                    "inputs must be 2-D matrices or vectors",
                ))
            } else {
                Ok((shape[0], shape[1]))
            }
        }
    }
}

fn value_into_tensor_for(value: Value) -> BuiltinResult<Tensor> {
    match value {
        Value::Tensor(t) => Ok(t),
        Value::LogicalArray(logical) => logical_to_tensor(&logical),
        Value::Num(n) => Tensor::new(vec![n], vec![1, 1])
            .map_err(|e| issymmetric_error_with_detail(&ISSYMMETRIC_ERROR_INTERNAL, e)),
        Value::Int(i) => Tensor::new(vec![i.to_f64()], vec![1, 1])
            .map_err(|e| issymmetric_error_with_detail(&ISSYMMETRIC_ERROR_INTERNAL, e)),
        Value::Bool(b) => Tensor::new(vec![if b { 1.0 } else { 0.0 }], vec![1, 1])
            .map_err(|e| issymmetric_error_with_detail(&ISSYMMETRIC_ERROR_INTERNAL, e)),
        other => Err(issymmetric_error_with_detail(
            &ISSYMMETRIC_ERROR_INVALID_INPUT,
            format!(
                "unsupported input type {}; expected numeric or logical values",
                crate::value_text!(other)
            ),
        )),
    }
}

fn logical_to_tensor(logical: &LogicalArray) -> BuiltinResult<Tensor> {
    let data: Vec<f64> = logical
        .data
        .iter()
        .map(|&b| if b != 0 { 1.0 } else { 0.0 })
        .collect();
    Tensor::new(data, logical.shape.clone())
        .map_err(|e| issymmetric_error_with_detail(&ISSYMMETRIC_ERROR_INTERNAL, e))
}

fn is_symmetric_real(tensor: &Tensor, mode: SymmetryMode, tol: f64) -> bool {
    let rows = tensor.rows();
    let cols = tensor.cols();
    debug_assert_eq!(rows, cols, "is_symmetric_real requires a square matrix");
    if let Some(storage) = tensor.integer_storage() {
        return is_symmetric_integer(storage, rows, cols, mode, tol);
    }
    for col in 0..cols {
        if matches!(mode, SymmetryMode::Skew) {
            let diag = floating_value_at(tensor, col + col * rows);
            if !real_within(diag, 0.0, tol) {
                return false;
            }
        }
        for row in 0..col {
            let a = floating_value_at(tensor, row + col * rows);
            let b = floating_value_at(tensor, col + row * rows);
            let (diff, reference) = match mode {
                SymmetryMode::Symmetric => (a, b),
                SymmetryMode::Skew => (a, -b),
            };
            if !real_within(diff, reference, tol) {
                return false;
            }
        }
    }
    true
}

fn floating_value_at(tensor: &Tensor, index: usize) -> f64 {
    match tensor
        .numeric_value_at(index)
        .expect("tensor storage length matches shape")
    {
        NumericScalar::F64(value) => value,
        NumericScalar::F32(value) => f64::from(value),
        _ => unreachable!("integer storage dispatches before floating comparison"),
    }
}

fn is_symmetric_integer(
    storage: &IntegerStorage,
    rows: usize,
    cols: usize,
    mode: SymmetryMode,
    tol: f64,
) -> bool {
    let values = storage.exact_values();
    for col in 0..cols {
        if matches!(mode, SymmetryMode::Skew) {
            let diag = &values[col + col * rows];
            if !integer_symmetry::zero_within(diag, tol) {
                return false;
            }
        }
        for row in 0..col {
            let a = &values[row + col * rows];
            let b = &values[col + row * rows];
            let ok = match mode {
                SymmetryMode::Symmetric => integer_symmetry::equal_within(a, b, tol),
                SymmetryMode::Skew => integer_symmetry::negated_equal_within(a, b, tol),
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

fn is_symmetric_complex(tensor: &ComplexTensor, mode: SymmetryMode, tol: f64) -> bool {
    let rows = tensor.rows();
    let cols = tensor.cols();
    debug_assert_eq!(rows, cols, "is_symmetric_complex requires a square matrix");
    let data = &tensor.materialize_f64();

    for col in 0..cols {
        if matches!(mode, SymmetryMode::Skew) {
            let (re, im) = data[col + col * rows];
            if !complex_within(re, im, 0.0, 0.0, tol) {
                return false;
            }
        }
        for row in 0..col {
            let (ar, ai) = data[row + col * rows];
            let (br, bi) = data[col + row * rows];
            let (target_r, target_i) = match mode {
                SymmetryMode::Symmetric => (br, bi),
                SymmetryMode::Skew => (-br, -bi),
            };
            if !complex_within(ar, ai, target_r, target_i, tol) {
                return false;
            }
        }
    }
    true
}

fn real_within(value: f64, reference: f64, tol: f64) -> bool {
    if value == reference {
        return true;
    }
    if !value.is_finite() || !reference.is_finite() {
        return false;
    }
    let diff = (value - reference).abs();
    diff <= tol
}

pub(super) fn complex_within(re: f64, im: f64, ref_re: f64, ref_im: f64, tol: f64) -> bool {
    if re == ref_re && im == ref_im {
        return true;
    }
    if !re.is_finite() || !im.is_finite() || !ref_re.is_finite() || !ref_im.is_finite() {
        return false;
    }
    let diff_r = re - ref_re;
    let diff_i = im - ref_im;
    diff_r.hypot(diff_i) <= tol
}

pub fn ensure_matrix_shape(shape: &[usize]) -> StructureKernelResult<(usize, usize)> {
    matrix_dimensions_for(shape)
}

pub fn issymmetric_host_real_tensor(
    tensor: &Tensor,
    skew: bool,
    tol: f64,
) -> StructureKernelResult<bool> {
    let (rows, cols) = matrix_dimensions_for(tensor.shape())?;
    if rows != cols {
        return Ok(false);
    }
    let mode = if skew {
        SymmetryMode::Skew
    } else {
        SymmetryMode::Symmetric
    };
    Ok(is_symmetric_real(tensor, mode, tol))
}

pub fn issymmetric_host_complex_tensor(
    tensor: &ComplexTensor,
    skew: bool,
    tol: f64,
) -> StructureKernelResult<bool> {
    let (rows, cols) = matrix_dimensions_for(tensor.shape())?;
    if rows != cols {
        return Ok(false);
    }
    let mode = if skew {
        SymmetryMode::Skew
    } else {
        SymmetryMode::Symmetric
    };
    Ok(is_symmetric_complex(tensor, mode, tol))
}

pub fn issymmetric_host_real_data(
    shape: &[usize],
    data: &[f64],
    skew: bool,
    tol: f64,
) -> StructureKernelResult<bool> {
    let (rows, cols) = matrix_dimensions_for(shape)?;
    if rows != cols {
        return Ok(false);
    }
    let tensor = Tensor::new(data.to_vec(), shape.to_vec())
        .map_err(|e| StructureKernelError::detail(NAME, &ISSYMMETRIC_ERROR_INTERNAL, e))?;
    issymmetric_host_real_tensor(&tensor, skew, tol)
}

pub fn issymmetric_host_complex_data(
    shape: &[usize],
    data: &[(f64, f64)],
    skew: bool,
    tol: f64,
) -> StructureKernelResult<bool> {
    let (rows, cols) = matrix_dimensions_for(shape)?;
    if rows != cols {
        return Ok(false);
    }
    let tensor = ComplexTensor::new(data.to_vec(), shape.to_vec())
        .map_err(|e| StructureKernelError::detail(NAME, &ISSYMMETRIC_ERROR_INTERNAL, e))?;
    issymmetric_host_complex_tensor(&tensor, skew, tol)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::common::test_support;
    use futures::executor::block_on;
    #[cfg(feature = "wgpu")]
    use runmat_accelerate::backend::wgpu::provider as wgpu_provider;
    use runmat_builtins::{ResolveContext, Type};
    use runmat_value::{
        IntValue, IntegerComplexStorage, IntegerStorage, LogicalArray, NumericStorage,
    };

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn symmetric_matrix_returns_true() {
        let a = runmat_value::SparseTensor::new_complex(
            2,
            2,
            vec![0, 1, 2],
            vec![1, 0],
            vec![(2., 3.), (2., -3.)],
        )
        .unwrap();
        assert_eq!(
            issymmetric_builtin(Value::SparseTensor(a), Vec::new()).unwrap(),
            Value::Bool(false)
        );

        let tensor = Tensor::new(
            vec![2.0, 1.0, 1.0, 1.0, 3.0, 4.0, 1.0, 4.0, 5.0],
            vec![3, 3],
        )
        .unwrap();
        let result = issymmetric_builtin(Value::Tensor(tensor), Vec::new()).expect("issymmetric");
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn issymmetric_type_returns_bool() {
        let out = logical_scalar_type(
            &[Type::Tensor {
                shape: Some(vec![Some(2), Some(2)]),
            }],
            &ResolveContext::new(Vec::new()),
        );
        assert_eq!(out, Type::Bool);
    }

    #[test]
    fn compatibility_mode_rejects_integer_tolerance_and_flag_alias_extensions() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let integer_error = block_on(super::issymmetric_builtin(
            Value::Int(IntValue::I32(1)),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect_err("integer input is an extension");
        assert_eq!(
            integer_error.identifier(),
            ISSYMMETRIC_INTEGER_INPUT_EXTENSION.error_identifier
        );
        let tolerance_error = block_on(super::issymmetric_builtin(
            Value::Num(1.0),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(0.0)]),
        ))
        .expect_err("tolerance form is an extension");
        assert_eq!(
            tolerance_error.identifier(),
            ISSYMMETRIC_TOLERANCE_EXTENSION.error_identifier
        );
        let alias_error = block_on(super::issymmetric_builtin(
            Value::Num(1.0),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
                "symmetric",
            )]),
        ))
        .expect_err("noncanonical flag alias is an extension");
        assert_eq!(
            alias_error.identifier(),
            ISSYMMETRIC_FLAG_ALIAS_EXTENSION.error_identifier
        );
    }

    #[test]
    fn issymmetric_descriptor_signatures_cover_core_forms() {
        let labels: Vec<&str> = ISSYMMETRIC_DESCRIPTOR
            .signatures
            .iter()
            .map(|signature| signature.label)
            .collect();
        assert!(labels.contains(&"tf = issymmetric(A)"));
        assert!(labels.contains(&"tf = issymmetric(A, option)"));
        assert!(labels.contains(&"tf = issymmetric(A, flag, tol)"));
        assert!(labels.contains(&"tf = issymmetric(A, tol, flag)"));
    }

    #[test]
    fn issymmetric_descriptor_errors_have_stable_codes() {
        let codes: Vec<&str> = ISSYMMETRIC_DESCRIPTOR
            .errors
            .iter()
            .map(|error| error.code)
            .collect();
        assert!(codes.contains(&"RM.ISSYMMETRIC.INVALID_ARGUMENT"));
        assert!(codes.contains(&"RM.ISSYMMETRIC.INVALID_INPUT"));
        assert!(codes.contains(&"RM.ISSYMMETRIC.INTERNAL"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn nonsymmetric_matrix_returns_false() {
        let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let result = issymmetric_builtin(Value::Tensor(tensor), Vec::new()).expect("issymmetric");
        assert_eq!(result, Value::Bool(false));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn skew_symmetric_flag_requires_zero_diagonal() {
        let tensor = Tensor::new(vec![0.0, 2.0, -2.0, 0.0], vec![2, 2]).unwrap();
        let result =
            issymmetric_builtin(Value::Tensor(tensor), vec![Value::from("skew")]).expect("skew");
        assert_eq!(result, Value::Bool(true));

        let tensor = Tensor::new(vec![1.0, -2.0, 2.0, 1.0], vec![2, 2]).unwrap();
        let result =
            issymmetric_builtin(Value::Tensor(tensor), vec![Value::from("skew")]).expect("skew");
        assert_eq!(result, Value::Bool(false));
    }

    #[test]
    fn issymmetric_uses_exact_integer_storage_above_f64_precision() {
        let lossy_left = 9_007_199_254_740_992_u64;
        let lossy_right = 9_007_199_254_740_993_u64;
        assert_eq!(lossy_left as f64, lossy_right as f64);

        let exact_mismatch = Tensor::new_integer(
            IntegerStorage::U64(vec![1, lossy_left, lossy_right, 1]),
            vec![2, 2],
        )
        .expect("typed uint64 matrix");
        let result =
            issymmetric_builtin(Value::Tensor(exact_mismatch), Vec::new()).expect("issymmetric");
        assert_eq!(result, Value::Bool(false));

        let exact_match = Tensor::new_integer(
            IntegerStorage::U64(vec![1, lossy_right, lossy_right, 1]),
            vec![2, 2],
        )
        .expect("typed uint64 matrix");
        let result =
            issymmetric_builtin(Value::Tensor(exact_match), Vec::new()).expect("issymmetric");
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn issymmetric_reads_native_single_storage() {
        let tensor =
            Tensor::from_numeric_storage(NumericStorage::F32(vec![1.0, 2.0, 2.0, 3.0]), vec![2, 2])
                .unwrap();
        assert_eq!(
            issymmetric_builtin(Value::Tensor(tensor), Vec::new()).unwrap(),
            Value::Bool(true)
        );
    }

    #[test]
    fn issymmetric_skew_uses_exact_signed_integer_negation() {
        let matrix = Tensor::new_integer(
            IntegerStorage::I64(vec![0, i64::MIN, i64::MAX, 0]),
            vec![2, 2],
        )
        .expect("typed int64 matrix");
        let result = issymmetric_builtin(Value::Tensor(matrix), vec![Value::from("skew")])
            .expect("issymmetric skew");
        assert_eq!(result, Value::Bool(false));

        let matrix = Tensor::new_integer(
            IntegerStorage::I64(vec![0, i64::MAX, -i64::MAX, 0]),
            vec![2, 2],
        )
        .expect("typed int64 matrix");
        let result = issymmetric_builtin(Value::Tensor(matrix), vec![Value::from("skew")])
            .expect("issymmetric skew");
        assert_eq!(result, Value::Bool(true));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn tolerance_allows_small_deviations() {
        let tensor = Tensor::new(vec![1.0, 1.0 + 1e-12, 1.0 - 1e-12, 1.0], vec![2, 2]).unwrap();
        let result = issymmetric_builtin(Value::Tensor(tensor), vec![Value::Num(1e-9)])
            .expect("issymmetric");
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn tolerance_reads_typed_integer_tensor_storage_exactly() {
        let tensor = Tensor::new(vec![1.0, 5.0, 4.0, 1.0], vec![2, 2]).unwrap();
        let tolerance =
            Tensor::new_integer(IntegerStorage::U16(vec![2]), vec![1, 1]).expect("tolerance");

        let result = issymmetric_builtin(Value::Tensor(tensor), vec![Value::Tensor(tolerance)])
            .expect("issymmetric");
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn tolerance_uses_all_integer_storage_classes_without_mirror() {
        let storages = vec![
            IntegerStorage::I8(vec![1]),
            IntegerStorage::I16(vec![1]),
            IntegerStorage::I32(vec![1]),
            IntegerStorage::I64(vec![1]),
            IntegerStorage::U8(vec![1]),
            IntegerStorage::U16(vec![1]),
            IntegerStorage::U32(vec![1]),
            IntegerStorage::U64(vec![1]),
        ];
        for storage in storages {
            let tolerance = Tensor::new_integer(storage, vec![1, 1]).expect("tolerance");
            assert_eq!(
                parse_tolerance_value(&Value::Tensor(tolerance)).unwrap(),
                1.0
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn complex_matrix_symmetry() {
        let tensor = ComplexTensor::new(
            vec![(1.0, 2.0), (3.0, -4.0), (3.0, -4.0), (5.0, 6.0)],
            vec![2, 2],
        )
        .unwrap();
        let result =
            issymmetric_builtin(Value::ComplexTensor(tensor), Vec::new()).expect("issymmetric");
        assert_eq!(result, Value::Bool(true));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn logical_matrix_promoted() {
        let logical = LogicalArray::new(vec![1, 0, 0, 1], vec![2, 2]).unwrap();
        let result =
            issymmetric_builtin(Value::LogicalArray(logical), Vec::new()).expect("issymmetric");
        assert_eq!(result, Value::Bool(true));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn non_square_returns_false() {
        let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let result = issymmetric_builtin(Value::Tensor(tensor), Vec::new()).expect("issymmetric");
        assert_eq!(result, Value::Bool(false));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn higher_dimensional_inputs_error() {
        let tensor = Tensor::new(vec![1.0; 8], vec![2, 2, 2]).unwrap();
        let err = issymmetric_builtin(Value::Tensor(tensor), Vec::new()).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("inputs must be 2-D matrices"),
            "unexpected error message: {message}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn tolerance_and_flag_in_any_order() {
        let tensor = Tensor::new(vec![0.0, 1.0, -1.0000000001, 0.0], vec![2, 2]).unwrap();
        let result = issymmetric_builtin(
            Value::Tensor(tensor.clone()),
            vec![Value::from("skew"), Value::Num(1e-9)],
        )
        .expect("issymmetric");
        assert_eq!(result, Value::Bool(true));

        let result = issymmetric_builtin(
            Value::Tensor(tensor),
            vec![Value::Num(1e-9), Value::from("skew")],
        )
        .expect("issymmetric");
        assert_eq!(result, Value::Bool(true));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn invalid_flag_errors() {
        let tensor = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let err =
            issymmetric_builtin(Value::Tensor(tensor), vec![Value::from("diagonal")]).unwrap_err();
        assert_eq!(
            err.identifier(),
            ISSYMMETRIC_ERROR_INVALID_ARGUMENT.identifier
        );
        let message = err.to_string();
        assert!(
            message.contains("unknown flag"),
            "unexpected error message: {message}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn duplicate_tolerance_errors() {
        let tensor = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let err = issymmetric_builtin(
            Value::Tensor(tensor),
            vec![Value::Num(1e-9), Value::Num(1e-6)],
        )
        .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("tolerance specified more than once"),
            "unexpected error message: {message}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn negative_tolerance_errors() {
        let tensor = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let err = issymmetric_builtin(Value::Tensor(tensor), vec![Value::Num(-1.0)]).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("tolerance must be >= 0"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn negative_typed_integer_tensor_tolerance_errors() {
        let tensor = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
        let tolerance =
            Tensor::new_integer(IntegerStorage::I16(vec![-1]), vec![1, 1]).expect("tolerance");
        let err =
            issymmetric_builtin(Value::Tensor(tensor), vec![Value::Tensor(tolerance)]).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("tolerance must be >= 0"),
            "unexpected error message: {message}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn scalar_inputs_follow_rules() {
        let result = issymmetric_builtin(Value::Num(5.0), Vec::new()).expect("issymmetric scalar");
        assert_eq!(result, Value::Bool(true));

        let result = issymmetric_builtin(Value::Int(IntValue::I32(0)), vec![Value::from("skew")])
            .expect("issymmetric skew scalar");
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn issymmetric_rejects_typed_complex_integer_inputs() {
        let tensor = ComplexTensor::new_integer(
            IntegerComplexStorage::new(
                IntegerStorage::U64(vec![u64::MAX]),
                IntegerStorage::U64(vec![1]),
            )
            .expect("storage"),
            vec![1, 1],
        )
        .expect("tensor");
        let err = issymmetric_builtin(Value::ComplexTensor(tensor), Vec::new())
            .expect_err("typed complex integer input must reject");
        assert!(err.message().contains("complex numbers with integer types"));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn issymmetric_gpu_roundtrip() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![2.0, 1.0, 1.0, 3.0], vec![2, 2]).unwrap();
            let view = runmat_accelerate_api::HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result =
                issymmetric_builtin(Value::GpuTensor(handle), Vec::new()).expect("issymmetric");
            assert_eq!(result, Value::Bool(true));
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[cfg(feature = "wgpu")]
    fn issymmetric_wgpu_matches_cpu() {
        let _ =
            wgpu_provider::register_wgpu_provider(wgpu_provider::WgpuProviderOptions::default());

        let tensor = Tensor::new(vec![1.0, 2.0, 2.0, 3.0], vec![2, 2]).unwrap();
        let cpu = issymmetric_builtin(Value::Tensor(tensor.clone()), Vec::new()).unwrap();

        let view = runmat_accelerate_api::HostTensorView {
            data: &tensor.materialize_f64(),
            shape: tensor.shape(),
        };
        let provider = runmat_accelerate_api::provider().unwrap();
        let handle = provider.upload(&view).unwrap();
        let gpu = issymmetric_builtin(Value::GpuTensor(handle.clone()), Vec::new()).unwrap();
        assert_eq!(cpu, gpu);

        let skew = Tensor::new(vec![0.0, 1.0, -1.0 - 1.0e-9, 0.0], vec![2, 2]).unwrap();
        let cpu_skew = issymmetric_builtin(
            Value::Tensor(skew.clone()),
            vec![Value::from("skew"), Value::Num(1.0e-6)],
        )
        .unwrap();
        let view_skew = runmat_accelerate_api::HostTensorView {
            data: &skew.materialize_f64(),
            shape: skew.shape(),
        };
        let handle_skew = provider.upload(&view_skew).unwrap();
        let gpu_skew = issymmetric_builtin(
            Value::GpuTensor(handle_skew.clone()),
            vec![Value::from("skew"), Value::Num(1.0e-6)],
        )
        .unwrap();
        assert_eq!(cpu_skew, gpu_skew);

        drop((handle, handle_skew));
    }

    fn issymmetric_builtin(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        block_on(super::issymmetric_builtin(
            value,
            crate::builtins::common::test_support::builtin_arguments(rest),
        ))
    }
}
