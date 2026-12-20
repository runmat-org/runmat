//! MATLAB-compatible `ndgrid` builtin.
use runmat_builtins::{
    NDGRID_ERROR_INTERNAL, NDGRID_ERROR_INVALID_AXIS, NDGRID_ERROR_MISSING_AXIS,
    NDGRID_ERROR_TOO_MANY_OUTPUTS,
};

#[cfg(test)]
use runmat_accelerate_api::HostTensorView;
use runmat_accelerate_api::{
    GpuTensorHandle, GpuTensorStorage, ProviderNdgridAxis, ProviderNdgridRequest,
};
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::{
    ComplexStorage, ComplexTensor, IntValue, IntegerStorage, LogicalArray, NumericDType,
    NumericStorage, Tensor, Value,
};

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::random_args::complex_tensor_into_value;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::builtins::common::tensor;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "ndgrid";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::array::creation::ndgrid")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: BUILTIN_NAME,
    op_kind: GpuOpKind::Custom("array_construct"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[ProviderHook::Custom("ndgrid")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Resident real/logical gpuArray vector inputs use the provider ndgrid hook when available; complex axes use exact owner-resolved gather, host expansion, and validated restoration.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::array::creation::ndgrid")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: BUILTIN_NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "ndgrid explicitly materialises dense coordinate arrays and therefore bypasses fusion.",
};

#[runtime_builtin(
    name = "ndgrid",
    binding_variant = "default",
    builtin_path = "crate::builtins::array::creation::ndgrid"
)]
async fn ndgrid_builtin(rest: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let out_count = crate::output_count::current_output_count();
    if matches!(out_count, Some(0)) {
        return Ok(Value::output_list(Vec::new()));
    }

    let eval = evaluate(rest.view(), out_count).await?;
    if let Some(count) = out_count {
        let mut outputs = Vec::with_capacity(count);
        for dim in 0..count {
            outputs.push(eval.output(dim).await?);
        }
        return Ok(Value::output_list(outputs));
    }

    eval.output(0).await
}

pub async fn evaluate(
    args: crate::call::FunctionArgumentView<'_>,
    requested_outputs: Option<usize>,
) -> BuiltinResult<NdgridEval> {
    let parsed = ParsedNdgrid::parse(args, requested_outputs).await?;
    let output_shape = output_shape_from_lengths(&parsed.axis_lengths);
    let output_count = parsed.output_count;

    if let Some(outputs) = try_provider_outputs(&parsed, &output_shape)? {
        return Ok(NdgridEval {
            outputs,
            residency: parsed.residency,
        });
    }

    let mut host_axes = Vec::with_capacity(parsed.axes.len());
    for axis in &parsed.axes {
        host_axes.push(axis_to_host_async(axis).await?);
    }
    let outputs = build_host_outputs(&host_axes, &output_shape, output_count)?
        .into_iter()
        .map(NdgridOutput::Host)
        .collect();

    Ok(NdgridEval {
        outputs,
        residency: parsed.residency,
    })
}

fn try_provider_outputs(
    parsed: &ParsedNdgrid,
    output_shape: &[usize],
) -> BuiltinResult<Option<Vec<NdgridOutput>>> {
    let OutputResidency::Gpu { device_id } = parsed.residency else {
        return Ok(None);
    };
    if parsed.output_count == 0 {
        return Ok(Some(Vec::new()));
    }

    let Some(provider) = runmat_accelerate_api::provider_for_device(device_id) else {
        return Ok(None);
    };

    let mut axes = Vec::with_capacity(parsed.output_count);
    for axis in parsed.axes.iter().take(parsed.output_count) {
        if matches!(axis.class(), OutputClass::Complex)
            || matches!(
                axis.class(),
                OutputClass::Real(
                    NumericDType::I8
                        | NumericDType::I16
                        | NumericDType::I32
                        | NumericDType::I64
                        | NumericDType::U8
                        | NumericDType::U16
                        | NumericDType::U32
                        | NumericDType::U64
                )
            )
        {
            return Ok(None);
        }
        let Some(handle) = axis.gpu_real() else {
            return Ok(None);
        };
        axes.push(ProviderNdgridAxis { handle });
    }

    let request = ProviderNdgridRequest {
        axes: &axes,
        output_shape,
        output_count: parsed.output_count,
    };
    let result = match provider.ndgrid(&request) {
        Ok(result) => result,
        Err(cause)
            if crate::builtins::common::gpu_helpers::provider_hook_allows_host_fallback(&cause) =>
        {
            return Ok(None);
        }
        Err(cause) => {
            return Err(crate::build_runtime_error(format!(
                "ndgrid: provider expansion failed: {cause}"
            ))
            .with_builtin(BUILTIN_NAME)
            .with_source(runmat_accelerate_api::ProviderExecutionError::from(cause))
            .build())
        }
    };
    if result.outputs.len() != parsed.output_count {
        return Err(gpu_helpers::reject_gpu_outputs(
            result.outputs,
            ndgrid_error_with_detail(
                &NDGRID_ERROR_INTERNAL,
                "provider returned wrong output count",
            ),
        ));
    }

    let protected: Vec<_> = axes.iter().map(|axis| axis.handle).collect();
    let mut outputs = Vec::with_capacity(result.outputs.len());
    let mut remaining = result.outputs.into_iter();
    for dim in 0..parsed.output_count {
        let handle = remaining.next().expect("validated ndgrid output count");
        let logical = parsed.axes[dim].class() == OutputClass::Logical;
        let validated =
            crate::builtins::common::random_args::validate_constructor_gpu_storage_protecting(
                BUILTIN_NAME,
                provider,
                handle,
                output_shape,
                GpuTensorStorage::Real,
                if logical {
                    None
                } else {
                    runmat_accelerate_api::handle_precision(axes[dim].handle)
                },
                None,
                logical,
                &protected,
            );
        let mut handle = match validated {
            Ok(handle) => handle,
            Err(error) => {
                return Err(gpu_helpers::reject_gpu_outputs(
                    outputs
                        .into_iter()
                        .filter_map(|output| match output {
                            NdgridOutput::Gpu(handle) => Some(handle),
                            NdgridOutput::Host(_) => None,
                        })
                        .chain(remaining),
                    error,
                ))
            }
        };
        if let Err(error) =
            gpu_helpers::propagate_output_provenance(&mut handle, protected.iter().copied())
        {
            return Err(gpu_helpers::reject_gpu_outputs(
                outputs
                    .into_iter()
                    .filter_map(|output| match output {
                        NdgridOutput::Gpu(handle) => Some(handle),
                        NdgridOutput::Host(_) => None,
                    })
                    .chain(std::iter::once(handle))
                    .chain(remaining),
                error,
            ));
        }
        runmat_accelerate_api::mark_residency(&handle);
        outputs.push(NdgridOutput::Gpu(handle));
    }
    Ok(Some(outputs))
}

struct ParsedNdgrid {
    axes: Vec<AxisData>,
    axis_lengths: Vec<usize>,
    output_count: usize,
    residency: OutputResidency,
}

impl ParsedNdgrid {
    async fn parse(
        args: crate::call::FunctionArgumentView<'_>,
        requested_outputs: Option<usize>,
    ) -> BuiltinResult<Self> {
        if args.is_empty() {
            return Err(ndgrid_error(&NDGRID_ERROR_MISSING_AXIS));
        }

        let mut prefer_gpu = false;
        let mut gpu_device_id = None;
        let force_host_for_integer_residency = args.iter().any(|value| {
            matches!(value, Value::GpuTensor(handle)
                if runmat_accelerate_api::handle_integer_type(handle).is_some()
                    && runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::Real)
        });
        let mut axes = Vec::with_capacity(args.len());
        for (index, value) in args.iter().cloned().enumerate() {
            let axis = axis_from_value(value, index, &mut prefer_gpu, &mut gpu_device_id).await?;
            axes.push(axis);
        }

        let output_count = match requested_outputs {
            Some(count) if args.len() == 1 || count <= axes.len() => count,
            Some(_) => return Err(ndgrid_error(&NDGRID_ERROR_TOO_MANY_OUTPUTS)),
            None => 1,
        };

        let expanded_axes = if args.len() == 1 && output_count > 1 {
            vec![axes[0].clone(); output_count]
        } else {
            axes
        };

        let axis_lengths = expanded_axes
            .iter()
            .map(|axis| axis.len)
            .collect::<Vec<_>>();
        let residency = if prefer_gpu && !force_host_for_integer_residency {
            OutputResidency::Gpu {
                device_id: gpu_device_id.unwrap_or(0),
            }
        } else {
            OutputResidency::Host
        };

        Ok(Self {
            axes: expanded_axes,
            axis_lengths,
            output_count,
            residency,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputClass {
    Real(NumericDType),
    Logical,
    Complex,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputResidency {
    Host,
    Gpu { device_id: u32 },
}

#[derive(Clone)]
struct AxisData {
    len: usize,
    storage: AxisStorage,
}

#[derive(Clone)]
enum AxisStorage {
    Numeric(NumericStorage),
    Logical(Vec<u8>),
    Complex(ComplexStorage),
    GpuReal {
        handle: GpuTensorHandle,
        class: OutputClass,
    },
}

impl AxisData {
    fn class(&self) -> OutputClass {
        match &self.storage {
            AxisStorage::Numeric(storage) => OutputClass::Real(storage.numeric_dtype()),
            AxisStorage::Logical(_) => OutputClass::Logical,
            AxisStorage::Complex(_) => OutputClass::Complex,
            AxisStorage::GpuReal { class, .. } => *class,
        }
    }

    fn gpu_real(&self) -> Option<&GpuTensorHandle> {
        match &self.storage {
            AxisStorage::GpuReal { handle, .. } => Some(handle),
            AxisStorage::Numeric(_) | AxisStorage::Logical(_) | AxisStorage::Complex(_) => None,
        }
    }
}

async fn axis_from_value(
    value: Value,
    index: usize,
    prefer_gpu: &mut bool,
    gpu_device_id: &mut Option<u32>,
) -> BuiltinResult<AxisData> {
    match value {
        Value::Tensor(tensor) => axis_from_tensor(tensor, index),
        Value::LogicalArray(logical) => axis_from_logical(logical, index),
        Value::Num(value) => Ok(real_scalar_axis(value, NumericDType::F64)),
        Value::Int(value) => Ok(integer_scalar_axis(value)),
        Value::Bool(value) => Ok(logical_scalar_axis(value)),
        Value::Complex(re, im) => Ok(AxisData {
            len: 1,
            storage: AxisStorage::Complex(ComplexStorage::F64(vec![(re, im)].into())),
        }),
        Value::ComplexTensor(tensor) => axis_from_complex_tensor(tensor, index),
        Value::GpuTensor(handle) => {
            if runmat_accelerate_api::handle_integer_type(&handle).is_some() {
                if runmat_accelerate_api::handle_storage(&handle)
                    == GpuTensorStorage::ComplexInterleaved
                {
                    if !is_vector_shape(handle.shape()) {
                        return Err(ndgrid_error_with_detail(
                            &NDGRID_ERROR_INVALID_AXIS,
                            format!(
                                "argument {} must be a vector, got shape {:?}",
                                index + 1,
                                handle.shape()
                            ),
                        ));
                    }
                    *prefer_gpu = true;
                    gpu_device_id.get_or_insert(handle.device_id());
                    return Ok(AxisData {
                        len: vector_len_from_shape(handle.shape()),
                        storage: AxisStorage::GpuReal {
                            handle,
                            class: OutputClass::Complex,
                        },
                    });
                }
                if runmat_accelerate_api::handle_is_explicit(&handle) {
                    return Err(ndgrid_error_with_detail(
                        &NDGRID_ERROR_INVALID_AXIS,
                        "integer gpuArray axes are not supported",
                    ));
                }
                return match gpu_helpers::gather_value_async(&Value::GpuTensor(handle)).await? {
                    Value::Tensor(tensor) => axis_from_tensor(tensor, index),
                    Value::Int(value) => Ok(integer_scalar_axis(value)),
                    other => Err(ndgrid_error_with_detail(
                        &NDGRID_ERROR_INVALID_AXIS,
                        format!(
                            "argument {} expected integer GPU data, got {__vt_other}",
                            index + 1,
                            __vt_other = crate::value_text!(other)
                        ),
                    )),
                };
            }
            *prefer_gpu = true;
            gpu_device_id.get_or_insert(handle.device_id());
            if is_vector_shape(handle.shape())
                && runmat_accelerate_api::handle_storage(&handle)
                    != GpuTensorStorage::ComplexInterleaved
            {
                let class = if runmat_accelerate_api::handle_is_logical(&handle) {
                    OutputClass::Logical
                } else {
                    OutputClass::Real(
                        runmat_accelerate_api::handle_precision(&handle)
                            .map(precision_to_dtype)
                            .unwrap_or(NumericDType::F64),
                    )
                };
                return Ok(AxisData {
                    len: vector_len_from_shape(handle.shape()),
                    storage: AxisStorage::GpuReal { handle, class },
                });
            }

            let gathered = gpu_helpers::gather_value_async(&Value::GpuTensor(handle)).await?;
            match gathered {
                Value::Tensor(tensor) => axis_from_tensor(tensor, index),
                Value::LogicalArray(logical) => axis_from_logical(logical, index),
                Value::ComplexTensor(tensor) => axis_from_complex_tensor(tensor, index),
                Value::Num(value) => Ok(real_scalar_axis(value, NumericDType::F64)),
                Value::Bool(value) => Ok(logical_scalar_axis(value)),
                Value::Complex(re, im) => Ok(AxisData {
                    len: 1,
                    storage: AxisStorage::Complex(ComplexStorage::F64(vec![(re, im)].into())),
                }),
                other => Err(ndgrid_error_with_detail(
                    &NDGRID_ERROR_INVALID_AXIS,
                    format!(
                        "argument {} got {__vt_other}",
                        index + 1,
                        __vt_other = crate::value_text!(other)
                    ),
                )),
            }
        }
        other => Err(ndgrid_error_with_detail(
            &NDGRID_ERROR_INVALID_AXIS,
            format!(
                "argument {} got {__vt_other}",
                index + 1,
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn precision_to_dtype(precision: runmat_accelerate_api::ProviderPrecision) -> NumericDType {
    match precision {
        runmat_accelerate_api::ProviderPrecision::F32 => NumericDType::F32,
        runmat_accelerate_api::ProviderPrecision::F64 => NumericDType::F64,
    }
}

fn real_scalar_axis(value: f64, dtype: NumericDType) -> AxisData {
    let storage = match dtype {
        NumericDType::F64 => NumericStorage::F64(vec![value]),
        NumericDType::F32 => NumericStorage::F32(vec![value as f32]),
        _ => unreachable!("real scalar axes use a floating dtype"),
    };
    AxisData {
        len: 1,
        storage: AxisStorage::Numeric(storage),
    }
}

fn integer_scalar_axis(value: IntValue) -> AxisData {
    let storage = NumericStorage::from(IntegerStorage::from_scalar(value));
    AxisData {
        len: 1,
        storage: AxisStorage::Numeric(storage),
    }
}

fn logical_scalar_axis(value: bool) -> AxisData {
    AxisData {
        len: 1,
        storage: AxisStorage::Logical(vec![u8::from(value)]),
    }
}

fn axis_from_tensor(tensor: Tensor, index: usize) -> BuiltinResult<AxisData> {
    if !is_vector_shape(tensor.shape()) {
        return Err(ndgrid_error_with_detail(
            &NDGRID_ERROR_INVALID_AXIS,
            format!(
                "argument {} must be a vector, got shape {:?}",
                index + 1,
                tensor.shape()
            ),
        ));
    }
    let storage = tensor
        .into_numeric_storage()
        .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err))?;
    let len = storage.len();
    Ok(AxisData {
        len,
        storage: AxisStorage::Numeric(storage),
    })
}

fn axis_from_logical(logical: LogicalArray, index: usize) -> BuiltinResult<AxisData> {
    if !is_vector_shape(&logical.shape) {
        return Err(ndgrid_error_with_detail(
            &NDGRID_ERROR_INVALID_AXIS,
            format!(
                "argument {} must be a vector, got shape {:?}",
                index + 1,
                logical.shape
            ),
        ));
    }
    let values = logical.data;
    Ok(AxisData {
        len: values.len(),
        storage: AxisStorage::Logical(values.into_vec()),
    })
}

fn axis_from_complex_tensor(tensor: ComplexTensor, index: usize) -> BuiltinResult<AxisData> {
    if !is_vector_shape(tensor.shape()) {
        return Err(ndgrid_error_with_detail(
            &NDGRID_ERROR_INVALID_AXIS,
            format!(
                "argument {} must be a vector, got shape {:?}",
                index + 1,
                tensor.shape()
            ),
        ));
    }
    let len = tensor::complex_tensor_element_len(&tensor);
    Ok(AxisData {
        len,
        storage: AxisStorage::Complex(tensor.into_complex_storage()),
    })
}

fn is_vector_shape(shape: &[usize]) -> bool {
    if shape.is_empty() {
        return true;
    }
    shape.iter().filter(|&&extent| extent > 1).count() <= 1
}

fn vector_len_from_shape(shape: &[usize]) -> usize {
    if shape.is_empty() {
        1
    } else if shape.contains(&0) {
        0
    } else {
        shape.iter().copied().max().unwrap_or(0)
    }
}

async fn axis_to_host_async(axis: &AxisData) -> BuiltinResult<AxisData> {
    let Some(handle) = axis.gpu_real() else {
        return Ok(axis.clone());
    };
    match gpu_helpers::gather_value_async(&Value::GpuTensor(handle.clone())).await? {
        Value::Tensor(tensor) => axis_from_tensor(tensor, 0),
        Value::LogicalArray(logical) => axis_from_logical(logical, 0),
        Value::ComplexTensor(tensor) => axis_from_complex_tensor(tensor, 0),
        Value::Num(value) => Ok(real_scalar_axis(value, NumericDType::F64)),
        Value::Bool(value) => Ok(logical_scalar_axis(value)),
        Value::Complex(re, im) => Ok(AxisData {
            len: 1,
            storage: AxisStorage::Complex(ComplexStorage::F64(vec![(re, im)].into())),
        }),
        other => Err(ndgrid_error_with_detail(
            &NDGRID_ERROR_INTERNAL,
            format!(
                "expected numeric GPU axis, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn output_shape_from_lengths(lengths: &[usize]) -> Vec<usize> {
    if lengths.len() == 1 {
        vec![lengths[0], 1]
    } else {
        lengths.to_vec()
    }
}

fn checked_element_count(shape: &[usize]) -> BuiltinResult<usize> {
    shape.iter().copied().try_fold(1usize, |acc, extent| {
        acc.checked_mul(extent).ok_or_else(|| {
            ndgrid_error_with_detail(
                &NDGRID_ERROR_INTERNAL,
                "output size exceeds platform limits",
            )
        })
    })
}

fn build_host_outputs(
    axes: &[AxisData],
    output_shape: &[usize],
    output_count: usize,
) -> BuiltinResult<Vec<GridOutput>> {
    let total = checked_element_count(output_shape)?;
    let strides = column_major_strides(output_shape)?;
    let mut outputs = Vec::new();
    outputs
        .try_reserve_exact(output_count)
        .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err.to_string()))?;
    for (dim, axis) in axes.iter().take(output_count).enumerate() {
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(total)
            .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err.to_string()))?;
        for linear_idx in 0..total {
            indices.push(coordinate_for_dim(linear_idx, output_shape, &strides, dim));
        }
        outputs.push(GridOutput {
            shape: output_shape.to_vec(),
            storage: GridStorage::from_axis(axis),
            indices,
        });
    }

    Ok(outputs)
}

fn column_major_strides(shape: &[usize]) -> BuiltinResult<Vec<usize>> {
    let mut strides = Vec::new();
    strides
        .try_reserve_exact(shape.len())
        .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err.to_string()))?;
    let mut stride = 1usize;
    for &extent in shape {
        strides.push(stride);
        stride = stride.checked_mul(extent).ok_or_else(|| {
            ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, "stride exceeds platform limits")
        })?;
    }
    Ok(strides)
}

fn coordinate_for_dim(idx: usize, shape: &[usize], strides: &[usize], dim: usize) -> usize {
    let extent = shape.get(dim).copied().unwrap_or(1);
    if extent == 0 {
        0
    } else {
        (idx / strides[dim]) % extent
    }
}

struct GridOutput {
    shape: Vec<usize>,
    storage: GridStorage,
    indices: Vec<usize>,
}

enum GridStorage {
    Numeric(NumericStorage),
    Logical(Vec<u8>),
    Complex(ComplexStorage),
}

impl GridStorage {
    fn from_axis(axis: &AxisData) -> Self {
        match &axis.storage {
            AxisStorage::Numeric(storage) => Self::Numeric(storage.clone()),
            AxisStorage::Logical(values) => Self::Logical(values.clone()),
            AxisStorage::Complex(storage) => Self::Complex(storage.clone()),
            AxisStorage::GpuReal { .. } => {
                unreachable!("ndgrid host output construction requires a gathered axis")
            }
        }
    }

    fn class(&self) -> OutputClass {
        match self {
            Self::Numeric(storage) => OutputClass::Real(storage.numeric_dtype()),
            Self::Logical(_) => OutputClass::Logical,
            Self::Complex(_) => OutputClass::Complex,
        }
    }
}

impl GridOutput {
    fn to_value(&self, residency: OutputResidency) -> BuiltinResult<Value> {
        match self.storage.class() {
            OutputClass::Real(dtype) => self.to_numeric_value(dtype, residency),
            OutputClass::Logical => self.to_logical_value(residency),
            OutputClass::Complex => self.to_complex_value(residency),
        }
    }

    fn to_numeric_value(
        &self,
        dtype: NumericDType,
        residency: OutputResidency,
    ) -> BuiltinResult<Value> {
        let GridStorage::Numeric(storage) = &self.storage else {
            return Err(ndgrid_error_with_detail(
                &NDGRID_ERROR_INTERNAL,
                "numeric output has nonnumeric authoritative storage",
            ));
        };
        let storage = storage
            .gather(&self.indices)
            .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err))?;
        if storage.numeric_dtype() != dtype {
            return Err(ndgrid_error_with_detail(
                &NDGRID_ERROR_INTERNAL,
                "numeric output storage class mismatch",
            ));
        }
        let tensor = Tensor::from_numeric_storage(storage, self.shape.clone())
            .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err))?;
        match residency {
            OutputResidency::Host if dtype != NumericDType::F32 => {
                Ok(tensor::tensor_into_value(tensor))
            }
            OutputResidency::Host => Ok(Value::Tensor(tensor)),
            OutputResidency::Gpu { .. }
                if matches!(
                    dtype,
                    NumericDType::I8
                        | NumericDType::I16
                        | NumericDType::I32
                        | NumericDType::I64
                        | NumericDType::U8
                        | NumericDType::U16
                        | NumericDType::U32
                        | NumericDType::U64
                ) =>
            {
                Err(ndgrid_error_with_detail(
                    &NDGRID_ERROR_INTERNAL,
                    "GPU-resident typed integer outputs are not supported",
                ))
            }
            OutputResidency::Gpu { device_id } => to_gpu_tensor_value(tensor, device_id),
        }
    }

    fn to_logical_value(&self, residency: OutputResidency) -> BuiltinResult<Value> {
        let GridStorage::Logical(values) = &self.storage else {
            return Err(ndgrid_error_with_detail(
                &NDGRID_ERROR_INTERNAL,
                "logical output has nonlogical authoritative storage",
            ));
        };
        let mut data = Vec::new();
        data.try_reserve_exact(self.indices.len())
            .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err.to_string()))?;
        for &index in &self.indices {
            data.push(*values.get(index).ok_or_else(|| {
                ndgrid_error_with_detail(
                    &NDGRID_ERROR_INTERNAL,
                    format!("logical axis index {index} out of bounds"),
                )
            })?);
        }
        let logical = LogicalArray::new(data, self.shape.clone())
            .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err))?;
        match residency {
            OutputResidency::Host if logical.data.len() == 1 => {
                Ok(Value::Bool(logical.data[0] != 0))
            }
            OutputResidency::Host => Ok(Value::LogicalArray(logical)),
            OutputResidency::Gpu { device_id } => to_logical_gpu_value(logical, device_id),
        }
    }

    fn to_complex_value(&self, residency: OutputResidency) -> BuiltinResult<Value> {
        let GridStorage::Complex(storage) = &self.storage else {
            return Err(ndgrid_error_with_detail(
                &NDGRID_ERROR_INTERNAL,
                "complex output has noncomplex authoritative storage",
            ));
        };
        let storage = storage
            .gather(&self.indices)
            .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err))?;
        let tensor = ComplexTensor::from_complex_storage(storage, self.shape.clone())
            .map_err(|err| ndgrid_error_with_detail(&NDGRID_ERROR_INTERNAL, err))?;
        match residency {
            OutputResidency::Host => Ok(complex_tensor_into_value(tensor)),
            OutputResidency::Gpu { device_id } => to_complex_gpu_tensor_value(tensor, device_id),
        }
    }
}

fn to_gpu_tensor_value(tensor: Tensor, device_id: u32) -> BuiltinResult<Value> {
    if let Some(provider) = runmat_accelerate_api::provider_for_device(device_id) {
        match gpu_helpers::upload_tensor(provider, &tensor) {
            Ok(handle) => {
                return Ok(Value::GpuTensor(handle));
            }
            Err(err) => return Err(err),
        }
    }
    Err(ndgrid_error_with_detail(
        &NDGRID_ERROR_INTERNAL,
        "no acceleration provider registered for GPU output",
    ))
}

fn to_logical_gpu_value(logical: LogicalArray, device_id: u32) -> BuiltinResult<Value> {
    let provider = runmat_accelerate_api::provider_for_device(device_id).ok_or_else(|| {
        ndgrid_error_with_detail(
            &NDGRID_ERROR_INTERNAL,
            "no acceleration provider registered for GPU output",
        )
    })?;
    let view = runmat_accelerate_api::HostLogicalTensorView {
        data: &logical.data,
        shape: &logical.shape,
    };
    let handle = provider.upload_logical(&view).map_err(|cause| {
        crate::build_runtime_error(format!("ndgrid: logical upload failed: {cause}"))
            .with_builtin(BUILTIN_NAME)
            .with_source(cause)
            .build()
    })?;
    gpu_helpers::logical_gpu_value(handle)
}

fn to_complex_gpu_tensor_value(tensor: ComplexTensor, device_id: u32) -> BuiltinResult<Value> {
    if let Some(provider) = runmat_accelerate_api::provider_for_device(device_id) {
        match gpu_helpers::upload_complex_tensor(provider, &tensor) {
            Ok(handle) => return gpu_helpers::complex_gpu_value(handle),
            Err(err) => return Err(err),
        }
    }
    Err(ndgrid_error_with_detail(
        &NDGRID_ERROR_INTERNAL,
        "no acceleration provider registered for GPU output",
    ))
}

pub struct NdgridEval {
    outputs: Vec<NdgridOutput>,
    residency: OutputResidency,
}

impl NdgridEval {
    pub async fn output(&self, dim: usize) -> BuiltinResult<Value> {
        let Some(output) = self.outputs.get(dim) else {
            return Err(ndgrid_error(&NDGRID_ERROR_TOO_MANY_OUTPUTS));
        };
        match output {
            NdgridOutput::Host(output) => output.to_value(self.residency),
            NdgridOutput::Gpu(handle) => Ok(Value::GpuTensor(handle.clone())),
        }
    }
}

enum NdgridOutput {
    Host(GridOutput),
    Gpu(GpuTensorHandle),
}

fn ndgrid_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn ndgrid_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {}", error.message, detail.as_ref()))
        .with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;
