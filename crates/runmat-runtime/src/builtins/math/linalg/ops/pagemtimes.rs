//! MATLAB-compatible `pagemtimes` builtin.

use runmat_accelerate_api::AccelProvider;
use runmat_builtins::BuiltinErrorDescriptor;

#[cfg(test)]
use runmat_builtins::PAGEMTIMES_DESCRIPTOR;
use runmat_builtins::{
    PAGEMTIMES_ERROR_INTERNAL, PAGEMTIMES_ERROR_INVALID_ARITY, PAGEMTIMES_ERROR_INVALID_INPUT,
    PAGEMTIMES_ERROR_INVALID_TRANSPOSE, PAGEMTIMES_ERROR_MATRIX_DIM_MISMATCH,
    PAGEMTIMES_ERROR_PAGE_DIM_MISMATCH, PAGEMTIMES_INTEGER_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{ComplexTensor, NumericDType, Tensor, Value};

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::random_args::{complex_tensor_into_value, keyword_of};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::builtins::common::tensor;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

const NAME: &str = "pagemtimes";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::linalg::ops::pagemtimes")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "pagemtimes",
    op_kind: GpuOpKind::Custom("pagemtimes"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[ProviderHook::Custom("pagefun")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Uses host-complete semantics for transpose/scalar forms and re-uploads GPU results; provider pagefun hooks may accelerate plain page products.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::linalg::ops::pagemtimes"
)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "pagemtimes",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes:
        "Acts as a fusion barrier because it performs batched matrix products over page dimensions.",
};

fn pagemtimes_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    pagemtimes_error_with_message(error, error.message)
}

fn pagemtimes_error_with_message(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn pagemtimes_invalid_input(message: impl Into<String>) -> RuntimeError {
    pagemtimes_error_with_message(&PAGEMTIMES_ERROR_INVALID_INPUT, message)
}

fn pagemtimes_internal(message: impl Into<String>) -> RuntimeError {
    pagemtimes_error_with_message(&PAGEMTIMES_ERROR_INTERNAL, message)
}

fn map_control_flow(err: RuntimeError) -> RuntimeError {
    let mut builder = build_runtime_error(err.message()).with_builtin(NAME);
    if let Some(identifier) = err.identifier() {
        builder = builder.with_identifier(identifier.to_string());
    }
    if let Some(task_id) = err.context.task_id.clone() {
        builder = builder.with_task_id(task_id);
    }
    if !err.context.call_stack.is_empty() {
        builder = builder.with_call_stack(err.context.call_stack.clone());
    }
    if let Some(phase) = err.context.phase.clone() {
        builder = builder.with_phase(phase);
    }
    builder.with_source(err).build()
}

#[runtime_builtin(
    name = "pagemtimes",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::ops::pagemtimes"
)]
async fn pagemtimes_builtin(
    first: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let call = PagemtimesCall::parse(first, rest)?;
    for value in [&call.lhs, &call.rhs] {
        if crate::builtins::common::validation::value_has_native_integer_class(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &PAGEMTIMES_INTEGER_INPUT_EXTENSION,
                NAME,
            )?;
        }
    }
    crate::builtins::common::validation::reject_typed_complex_integer(&call.lhs, NAME)?;
    crate::builtins::common::validation::reject_typed_complex_integer(&call.rhs, NAME)?;
    for value in [&call.lhs, &call.rhs] {
        if crate::builtins::common::validation::value_has_native_integer_class(value)
            && !crate::builtins::common::validation::native_integer_value_is_exact_f64_async(value)
                .await?
        {
            return Err(pagemtimes_invalid_input(
                "pagemtimes: integer input must be exactly representable as double",
            ));
        }
    }
    pagemtimes_eval(call).await
}

async fn pagemtimes_eval(call: PagemtimesCall) -> BuiltinResult<Value> {
    let wants_gpu = call.contains_gpu();
    let provider = gpu_provider_for_call(&call);

    let lhs = gather_if_needed_async(&call.lhs)
        .await
        .map_err(map_control_flow)?;
    let rhs = gather_if_needed_async(&call.rhs)
        .await
        .map_err(map_control_flow)?;

    let lhs = PageInput::from_value(lhs)?;
    let rhs = PageInput::from_value(rhs)?;
    let output = pagemtimes_host(&lhs, call.transp_lhs, &rhs, call.transp_rhs)?;
    output.into_value(wants_gpu, provider)
}

fn gpu_provider_for_call(call: &PagemtimesCall) -> Option<&'static dyn AccelProvider> {
    [&call.lhs, &call.rhs]
        .iter()
        .find_map(|value| match value {
            Value::GpuTensor(handle) => runmat_accelerate_api::provider_for_handle(handle),
            _ => None,
        })
        .or_else(runmat_accelerate_api::provider)
}

#[derive(Clone)]
struct PagemtimesCall {
    lhs: Value,
    rhs: Value,
    transp_lhs: PageTranspose,
    transp_rhs: PageTranspose,
}

impl PagemtimesCall {
    fn parse(first: Value, mut rest: crate::call::BuiltinArguments) -> BuiltinResult<Self> {
        match rest.len() {
            1 => Ok(Self {
                lhs: first,
                rhs: rest.pop_front().expect("one rhs"),
                transp_lhs: PageTranspose::None,
                transp_rhs: PageTranspose::None,
            }),
            3 => {
                let transp_lhs = PageTranspose::parse(&rest.pop_front().expect("transpose lhs"))?;
                let rhs = rest.pop_front().expect("rhs");
                let transp_rhs = PageTranspose::parse(&rest.pop_front().expect("transpose rhs"))?;
                Ok(Self {
                    lhs: first,
                    rhs,
                    transp_lhs,
                    transp_rhs,
                })
            }
            _ => Err(pagemtimes_error(&PAGEMTIMES_ERROR_INVALID_ARITY)),
        }
    }

    fn contains_gpu(&self) -> bool {
        matches!(self.lhs, Value::GpuTensor(_)) || matches!(self.rhs, Value::GpuTensor(_))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageTranspose {
    None,
    Transpose,
    CTranspose,
}

impl PageTranspose {
    fn parse(value: &Value) -> BuiltinResult<Self> {
        match keyword_of(value)?.as_deref() {
            Some("none") => Ok(Self::None),
            Some("transpose") => Ok(Self::Transpose),
            Some("ctranspose") => Ok(Self::CTranspose),
            _ => Err(pagemtimes_error(&PAGEMTIMES_ERROR_INVALID_TRANSPOSE)),
        }
    }

    fn swaps(self) -> bool {
        !matches!(self, Self::None)
    }

    fn conjugates(self) -> bool {
        matches!(self, Self::CTranspose)
    }
}

#[derive(Clone)]
struct PageInput {
    rows: usize,
    cols: usize,
    page_dims: Vec<usize>,
    dtype: NumericDType,
    data: PageData,
}

#[derive(Clone)]
enum PageData {
    Real(Vec<f64>),
    Complex(Vec<(f64, f64)>),
}

impl PageInput {
    fn from_value(value: Value) -> BuiltinResult<Self> {
        match value {
            Value::Num(n) => {
                Self::from_tensor(Tensor::new(vec![n], vec![1, 1]).map_err(|err| {
                    pagemtimes_internal(format!("pagemtimes: failed to build scalar ({err})"))
                })?)
            }
            Value::Complex(re, im) => Self::from_complex_tensor(
                ComplexTensor::new(vec![(re, im)], vec![1, 1]).map_err(|err| {
                    pagemtimes_internal(format!("pagemtimes: failed to build scalar ({err})"))
                })?,
            ),
            Value::Tensor(tensor) => Self::from_tensor(tensor),
            Value::ComplexTensor(tensor) => Self::from_complex_tensor(tensor),
            other => Err(pagemtimes_invalid_input(format!(
                "pagemtimes: unsupported input type {}",
                type_name(&other)
            ))),
        }
    }

    fn from_tensor(tensor: Tensor) -> BuiltinResult<Self> {
        let dtype = tensor.numeric_dtype();
        let output_dtype = if matches!(dtype, NumericDType::F32) {
            NumericDType::F32
        } else {
            NumericDType::F64
        };
        let shape = canonical_matrix_shape(tensor.shape());
        let expected = checked_product(&shape)?;
        let data = tensor::tensor_into_values_f64(tensor);
        if data.len() != expected {
            return Err(pagemtimes_internal(
                "pagemtimes: tensor data length does not match shape",
            ));
        }
        Ok(Self {
            rows: shape[0],
            cols: shape[1],
            page_dims: shape.get(2..).unwrap_or(&[]).to_vec(),
            dtype: output_dtype,
            data: PageData::Real(data),
        })
    }

    fn from_complex_tensor(tensor: ComplexTensor) -> BuiltinResult<Self> {
        let shape = canonical_matrix_shape(tensor.shape());
        let expected = checked_product(&shape)?;
        let dtype = tensor.numeric_dtype();
        let data = tensor.materialize_f64();
        if data.len() != expected {
            return Err(pagemtimes_internal(
                "pagemtimes: complex tensor data length does not match shape",
            ));
        }
        Ok(Self {
            rows: shape[0],
            cols: shape[1],
            page_dims: shape.get(2..).unwrap_or(&[]).to_vec(),
            dtype,
            data: PageData::Complex(data),
        })
    }

    fn transformed_rows(&self, transpose: PageTranspose) -> usize {
        if transpose.swaps() {
            self.cols
        } else {
            self.rows
        }
    }

    fn transformed_cols(&self, transpose: PageTranspose) -> usize {
        if transpose.swaps() {
            self.rows
        } else {
            self.cols
        }
    }

    fn is_complex(&self) -> bool {
        matches!(self.data, PageData::Complex(_))
    }

    fn page_size(&self) -> BuiltinResult<usize> {
        self.rows
            .checked_mul(self.cols)
            .ok_or_else(|| pagemtimes_internal("pagemtimes: page size overflow"))
    }

    fn value_at(
        &self,
        row: usize,
        col: usize,
        transpose: PageTranspose,
        coords: &[usize],
    ) -> BuiltinResult<(f64, f64)> {
        let (source_row, source_col) = if transpose.swaps() {
            (col, row)
        } else {
            (row, col)
        };
        let page = source_page_index(&self.page_dims, coords)?;
        let offset = page
            .checked_mul(self.page_size()?)
            .and_then(|base| {
                source_col
                    .checked_mul(self.rows)
                    .and_then(|c| base.checked_add(c))
            })
            .and_then(|base| base.checked_add(source_row))
            .ok_or_else(|| pagemtimes_internal("pagemtimes: source index overflow"))?;
        match &self.data {
            PageData::Real(data) => data
                .get(offset)
                .map(|value| (*value, 0.0))
                .ok_or_else(|| pagemtimes_internal("pagemtimes: source index out of bounds")),
            PageData::Complex(data) => data
                .get(offset)
                .copied()
                .map(|(re, im)| {
                    if transpose.conjugates() {
                        (re, -im)
                    } else {
                        (re, im)
                    }
                })
                .ok_or_else(|| pagemtimes_internal("pagemtimes: source index out of bounds")),
        }
    }
}

enum PageOutput {
    Real(Tensor),
    Complex(ComplexTensor),
}

impl PageOutput {
    fn into_value(
        self,
        wants_gpu: bool,
        provider: Option<&'static dyn AccelProvider>,
    ) -> BuiltinResult<Value> {
        match self {
            Self::Real(tensor) => {
                if wants_gpu {
                    if let Some(provider) = provider {
                        let handle =
                            gpu_helpers::upload_tensor(provider, &tensor).map_err(|err| {
                                pagemtimes_internal(format!(
                                    "pagemtimes: gpu upload failed ({err})"
                                ))
                            })?;
                        return gpu_helpers::resident_gpu_value(handle);
                    }
                }
                Ok(tensor::tensor_into_value(tensor))
            }
            Self::Complex(tensor) => {
                if wants_gpu {
                    if let Some(provider) = provider {
                        let handle = gpu_helpers::upload_complex_tensor(provider, &tensor)?;
                        return gpu_helpers::complex_gpu_value(handle);
                    }
                }
                Ok(complex_tensor_into_value(tensor))
            }
        }
    }
}

fn pagemtimes_host(
    lhs: &PageInput,
    lhs_transpose: PageTranspose,
    rhs: &PageInput,
    rhs_transpose: PageTranspose,
) -> BuiltinResult<PageOutput> {
    let lhs_rows = lhs.transformed_rows(lhs_transpose);
    let lhs_cols = lhs.transformed_cols(lhs_transpose);
    let rhs_rows = rhs.transformed_rows(rhs_transpose);
    let rhs_cols = rhs.transformed_cols(rhs_transpose);
    let lhs_scalar = lhs_rows == 1 && lhs_cols == 1;
    let rhs_scalar = rhs_rows == 1 && rhs_cols == 1;

    let (out_rows, out_cols) = if lhs_scalar && rhs_scalar {
        (1, 1)
    } else if lhs_scalar {
        (rhs_rows, rhs_cols)
    } else if rhs_scalar {
        (lhs_rows, lhs_cols)
    } else {
        if lhs_cols != rhs_rows {
            return Err(pagemtimes_error_with_message(
                &PAGEMTIMES_ERROR_MATRIX_DIM_MISMATCH,
                format!(
                    "pagemtimes: inner matrix dimensions must agree ({}x{} * {}x{})",
                    lhs_rows, lhs_cols, rhs_rows, rhs_cols
                ),
            ));
        }
        (lhs_rows, rhs_cols)
    };

    let page_dims = broadcast_page_dims(&lhs.page_dims, &rhs.page_dims)?;
    let page_volume = checked_product_or_one(&page_dims)?;
    let element_count = out_rows
        .checked_mul(out_cols)
        .and_then(|n| n.checked_mul(page_volume))
        .ok_or_else(|| pagemtimes_internal("pagemtimes: result size overflow"))?;
    let mut shape = vec![out_rows, out_cols];
    shape.extend_from_slice(&page_dims);

    let complex_output = lhs.is_complex() || rhs.is_complex();
    let mut coords = vec![0usize; page_dims.len()];

    if complex_output {
        let mut data = Vec::with_capacity(element_count);
        for page_index in 0..page_volume {
            if page_index > 0 {
                increment_coords(&mut coords, &page_dims);
            }
            write_complex_page(
                lhs,
                lhs_transpose,
                rhs,
                rhs_transpose,
                lhs_scalar,
                rhs_scalar,
                out_rows,
                out_cols,
                lhs_cols,
                &coords,
                &mut data,
            )?;
        }
        let dtype = if lhs.dtype == NumericDType::F32 && rhs.dtype == NumericDType::F32 {
            NumericDType::F32
        } else {
            NumericDType::F64
        };
        let tensor =
            ComplexTensor::from_f64_values_with_dtype(data, shape, dtype).map_err(|err| {
                pagemtimes_internal(format!(
                    "pagemtimes: failed to build complex result ({err})"
                ))
            })?;
        Ok(PageOutput::Complex(tensor))
    } else {
        let mut data = Vec::with_capacity(element_count);
        for page_index in 0..page_volume {
            if page_index > 0 {
                increment_coords(&mut coords, &page_dims);
            }
            write_real_page(
                lhs,
                lhs_transpose,
                rhs,
                rhs_transpose,
                lhs_scalar,
                rhs_scalar,
                out_rows,
                out_cols,
                lhs_cols,
                &coords,
                &mut data,
            )?;
        }
        let dtype = if lhs.dtype == NumericDType::F32 && rhs.dtype == NumericDType::F32 {
            NumericDType::F32
        } else {
            NumericDType::F64
        };
        if dtype == NumericDType::F32 {
            for value in &mut data {
                *value = (*value as f32) as f64;
            }
        }
        let tensor = Tensor::new_with_dtype(data, shape, dtype).map_err(|err| {
            pagemtimes_internal(format!("pagemtimes: failed to build result ({err})"))
        })?;
        Ok(PageOutput::Real(tensor))
    }
}

#[allow(clippy::too_many_arguments)]
fn write_real_page(
    lhs: &PageInput,
    lhs_transpose: PageTranspose,
    rhs: &PageInput,
    rhs_transpose: PageTranspose,
    lhs_scalar: bool,
    rhs_scalar: bool,
    out_rows: usize,
    out_cols: usize,
    kdim: usize,
    coords: &[usize],
    out: &mut Vec<f64>,
) -> BuiltinResult<()> {
    for col in 0..out_cols {
        for row in 0..out_rows {
            let value = if lhs_scalar {
                let scalar = lhs.value_at(0, 0, lhs_transpose, coords)?.0;
                scalar * rhs.value_at(row, col, rhs_transpose, coords)?.0
            } else if rhs_scalar {
                let scalar = rhs.value_at(0, 0, rhs_transpose, coords)?.0;
                lhs.value_at(row, col, lhs_transpose, coords)?.0 * scalar
            } else {
                let mut acc = 0.0;
                for k in 0..kdim {
                    acc += lhs.value_at(row, k, lhs_transpose, coords)?.0
                        * rhs.value_at(k, col, rhs_transpose, coords)?.0;
                }
                acc
            };
            out.push(value);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_complex_page(
    lhs: &PageInput,
    lhs_transpose: PageTranspose,
    rhs: &PageInput,
    rhs_transpose: PageTranspose,
    lhs_scalar: bool,
    rhs_scalar: bool,
    out_rows: usize,
    out_cols: usize,
    kdim: usize,
    coords: &[usize],
    out: &mut Vec<(f64, f64)>,
) -> BuiltinResult<()> {
    for col in 0..out_cols {
        for row in 0..out_rows {
            let value = if lhs_scalar {
                let scalar = lhs.value_at(0, 0, lhs_transpose, coords)?;
                complex_mul(scalar, rhs.value_at(row, col, rhs_transpose, coords)?)
            } else if rhs_scalar {
                let scalar = rhs.value_at(0, 0, rhs_transpose, coords)?;
                complex_mul(lhs.value_at(row, col, lhs_transpose, coords)?, scalar)
            } else {
                let mut acc = (0.0, 0.0);
                for k in 0..kdim {
                    acc = complex_add(
                        acc,
                        complex_mul(
                            lhs.value_at(row, k, lhs_transpose, coords)?,
                            rhs.value_at(k, col, rhs_transpose, coords)?,
                        ),
                    );
                }
                acc
            };
            out.push(value);
        }
    }
    Ok(())
}

fn complex_mul((ar, ai): (f64, f64), (br, bi): (f64, f64)) -> (f64, f64) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

fn complex_add((ar, ai): (f64, f64), (br, bi): (f64, f64)) -> (f64, f64) {
    (ar + br, ai + bi)
}

fn broadcast_page_dims(lhs: &[usize], rhs: &[usize]) -> BuiltinResult<Vec<usize>> {
    let rank = lhs.len().max(rhs.len());
    let mut out = vec![1usize; rank];
    for dim in 0..rank {
        let lhs_extent = lhs.get(dim).copied().unwrap_or(1);
        let rhs_extent = rhs.get(dim).copied().unwrap_or(1);
        out[dim] = match (lhs_extent, rhs_extent) {
            (a, b) if a == b => a,
            (1, value) => value,
            (value, 1) => value,
            (a, b) => {
                return Err(pagemtimes_error_with_message(
                    &PAGEMTIMES_ERROR_PAGE_DIM_MISMATCH,
                    format!(
                        "pagemtimes: page dimension {} mismatch ({} vs {})",
                        dim + 3,
                        a,
                        b
                    ),
                ))
            }
        };
    }
    Ok(out)
}

fn source_page_index(page_dims: &[usize], coords: &[usize]) -> BuiltinResult<usize> {
    let mut stride = 1usize;
    let mut index = 0usize;
    for dim in 0..coords.len() {
        let extent = page_dims.get(dim).copied().unwrap_or(1);
        if extent == 0 {
            return Err(pagemtimes_internal(
                "pagemtimes: cannot index an empty page extent",
            ));
        }
        let coord = if extent == 1 { 0 } else { coords[dim] };
        if coord >= extent {
            return Err(pagemtimes_internal("pagemtimes: page index out of bounds"));
        }
        index = index
            .checked_add(coord.checked_mul(stride).ok_or_else(|| {
                pagemtimes_internal("pagemtimes: page index multiplication overflow")
            })?)
            .ok_or_else(|| pagemtimes_internal("pagemtimes: page index overflow"))?;
        stride = stride
            .checked_mul(extent)
            .ok_or_else(|| pagemtimes_internal("pagemtimes: page stride overflow"))?;
    }
    Ok(index)
}

fn increment_coords(coords: &mut [usize], dims: &[usize]) {
    for dim in 0..coords.len() {
        coords[dim] += 1;
        if coords[dim] < dims[dim] {
            return;
        }
        coords[dim] = 0;
    }
}

fn checked_product(shape: &[usize]) -> BuiltinResult<usize> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| pagemtimes_internal("pagemtimes: shape size overflow"))
    })
}

fn checked_product_or_one(shape: &[usize]) -> BuiltinResult<usize> {
    if shape.is_empty() {
        Ok(1)
    } else {
        checked_product(shape)
    }
}

fn canonical_matrix_shape(shape: &[usize]) -> Vec<usize> {
    match shape.len() {
        0 => vec![1, 1],
        1 => vec![1, shape[0]],
        _ => shape.to_vec(),
    }
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Int(_) => "integer",
        Value::Num(_) => "double",
        Value::Complex(_, _) => "complex double",
        Value::Bool(_) => "logical",
        Value::LogicalArray(_) => "logical array",
        Value::String(_) => "string",
        Value::StringArray(_) => "string array",
        Value::CharArray(_) => "char array",
        Value::Symbolic(_) => "sym",
        Value::SymbolicArray(_) => "symbolic array",
        Value::Tensor(_) => "numeric array",
        Value::SparseTensor(_) => "sparse array",
        Value::ComplexTensor(_) => "complex array",
        Value::Cell(_) => "cell array",
        Value::Struct(_) | Value::StructArray(_) => "struct",
        Value::GpuTensor(_) => "gpuArray",
        Value::ObjectArray(_) | Value::Object(_) => "object",
        Value::HandleObject(_) => "handle object",
        Value::Listener(_) => "listener",
        Value::ScopedFunctionHandle(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_) => "function handle",
        Value::Closure(_) => "closure",
        Value::ClassRef(_) => "class reference",
        Value::MException(_) => "MException",
        Value::OutputList(_) => "output list",
        Value::Future(_) => "future",
        Value::Task(_) => "task",
        Value::Pool(_) => "pool",
        Value::Job(_) => "job",
        Value::Distributed(_) => "distributed",
        Value::Composite(_) => "Composite",
        Value::Foreign(_) => "foreign reference",
    }
}

#[cfg(test)]
fn handle_is_complex(value: &Value) -> bool {
    matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_storage(handle) == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved)
}

#[cfg(test)]
mod tests;
