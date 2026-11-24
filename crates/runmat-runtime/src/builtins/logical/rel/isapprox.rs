//! Elementwise approximate equality on the host, with typed integer distance.
mod criteria;

use crate::builtins::common::broadcast::{BroadcastPlan, PreparedBroadcastPlan};
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan, HostAllocationPolicy,
    HostAllocationReceipt, HostTypedWorkspace,
};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use criteria::{Element, Tolerance};
use runmat_types::geometry::ConcreteBroadcastDimensions;
use runmat_value::{
    ComplexElement, ExactHostLogicalTensorAllocation, LogicalArray, NumericDType, NumericScalar,
    Value,
};

const NAME: &str = "isapprox";

#[runmat_macros::runtime_builtin(
    name = "isapprox",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::logical::rel::isapprox"
)]
async fn isapprox_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    evaluate(runtime.as_ref(), &args).await
}

async fn evaluate(
    runtime: Option<&RuntimeContext>,
    args: &crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::ISAPPROX_DESCRIPTOR,
        &runmat_builtins::ISAPPROX_ERROR,
        NAME,
        runtime,
    )?;
    if !matches!(args.len(), 2..=4 | 6) {
        return Err(invalid(
            "expected two arrays and a tolerance level or tolerance name-value pairs",
        ));
    }
    let a = Operand::new(&args[0])?;
    let b = Operand::new(&args[1])?;
    if (a.complex() || b.complex()) && !(a.floating() && b.floating()) {
        return Err(invalid(
            "if either input is complex, both inputs must be single or double",
        ));
    }
    let tolerance = parse_tolerance(runtime, args, a.single() || b.single())?;
    let dimensions = ConcreteBroadcastDimensions::new(a.shape(), b.shape())
        .map_err(|error| invalid(error.to_string()))?;
    let len = dimensions
        .element_count()
        .ok_or_else(|| invalid("output element count overflows"))?;
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    let scan = |ai, bi| tolerance.matches(a.element(ai), b.element(bi));
    if len == 1 {
        return Ok(Value::Bool(scan(0, 0)));
    }
    if let (Some(runtime), Some(owner)) = (runtime, owner.as_ref()) {
        let failed = |cause| allocation(Some(runtime), cause);
        let rank = dimensions.rank();
        let bytes = HostTypedWorkspace::<usize>::quoted_bytes(rank)
            .map_err(failed)?
            .checked_add(PreparedBroadcastPlan::quoted_bytes(rank).map_err(failed)?)
            .ok_or_else(|| failed(HostAllocationError::Overflow))?;
        let plan = HostAllocationPlan::new(bytes, 0).map_err(failed)?;
        let metadata = HostAllocationReceipt::admit(Some(runtime), plan)
            .map_err(failed)?
            .ok_or_else(|| failed(HostAllocationError::StaleAuthority))?;
        let mut shape = metadata
            .temporary_typed::<usize>(runtime, rank)
            .map_err(failed)?;
        for (axis, extent) in shape.as_mut_slice().iter_mut().enumerate() {
            *extent = dimensions
                .dimension(axis)
                .expect("validated broadcast dimensions");
            if axis % 1024 == 0 {
                metadata.checkpoint(runtime).map_err(failed)?;
            }
        }
        let shape = shape.as_slice();
        let retained = HostAllocationPlan::retained_logical_tensor_bytes(shape).map_err(failed)?;
        let output_plan = HostAllocationPlan::new(0, retained).map_err(failed)?;
        let receipt = HostAllocationReceipt::admit(Some(runtime), output_plan)
            .map_err(failed)?
            .ok_or_else(|| failed(HostAllocationError::StaleAuthority))?;
        let mut output = receipt
            .with_output_allocation(runtime, |permit| {
                ExactHostLogicalTensorAllocation::new(shape, permit)
            })
            .map_err(failed)?;
        let mut broadcast =
            PreparedBroadcastPlan::prepare(&metadata, runtime, a.shape(), b.shape(), shape)
                .map_err(failed)?;
        let mut budget = runtime.cpu_cooperation();
        for (index, ai, bi) in broadcast.iter() {
            output.as_mut_slice()[index] = u8::from(scan(ai, bi));
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
            metadata.checkpoint(runtime).map_err(failed)?;
        }
        owner.check(runtime).map_err(failed)?;
        receipt.checkpoint(runtime).map_err(failed)?;
        let value = output.into_array().map_err(|cause| failed(cause.into()))?;
        receipt.checkpoint(runtime).map_err(failed)?;
        return Ok(Value::LogicalArray(value));
    }

    let check = || match HostAllocationReceipt::policy(runtime) {
        Ok(HostAllocationPolicy::Unbounded) => Ok(()),
        Ok(HostAllocationPolicy::Managed) => {
            Err(allocation(runtime, HostAllocationError::StaleAuthority))
        }
        Err(cause) => Err(allocation(runtime, cause)),
    };
    check()?;
    let broadcast = BroadcastPlan::new(a.shape(), b.shape()).map_err(invalid)?;
    let mut data =
        runmat_value::exact_capacity_vec(len).map_err(|cause| allocation(runtime, cause.into()))?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for (_, ai, bi) in broadcast.iter() {
        data.push(u8::from(scan(ai, bi)));
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            check()?;
        }
    }
    check()?;
    LogicalArray::new(data, broadcast.output_shape().to_vec())
        .map(Value::LogicalArray)
        .map_err(invalid)
}

struct Operand<'a> {
    value: &'a Value,
    scalar_or_sparse_shape: [usize; 2],
    dtype: NumericDType,
}

impl<'a> Operand<'a> {
    fn new(value: &'a Value) -> BuiltinResult<Self> {
        let mut scalar_or_sparse_shape = [1, 1];
        let dtype =
            match value {
                Value::Num(_) | Value::Complex(..) => NumericDType::F64,
                Value::Int(value) => value.numeric_dtype(),
                Value::Tensor(value) => value.numeric_dtype(),
                Value::ComplexTensor(value)
                    if matches!(value.numeric_dtype(), NumericDType::F32 | NumericDType::F64) =>
                {
                    value.numeric_dtype()
                }
                Value::SparseTensor(value) if !value.is_logical() => {
                    scalar_or_sparse_shape = [value.rows, value.cols];
                    value.numeric_dtype().expect("numeric sparse class")
                }
                _ => return Err(invalid(
                    "operands must be host numeric arrays; complex data must be single or double",
                )),
            };
        Ok(Self {
            value,
            scalar_or_sparse_shape,
            dtype,
        })
    }

    fn single(&self) -> bool {
        self.dtype == NumericDType::F32
    }

    fn floating(&self) -> bool {
        matches!(self.dtype, NumericDType::F32 | NumericDType::F64)
    }

    fn complex(&self) -> bool {
        match self.value {
            Value::Complex(..) | Value::ComplexTensor(_) => true,
            Value::SparseTensor(value) => value.is_complex(),
            _ => false,
        }
    }

    fn shape(&self) -> &[usize] {
        match self.value {
            Value::Tensor(value) => value.shape(),
            Value::ComplexTensor(value) => value.shape(),
            _ => &self.scalar_or_sparse_shape,
        }
    }

    fn element(&self, index: usize) -> Element {
        fn floating(real: f64, imag: f64) -> Element {
            Element(NumericScalar::F64(real), imag)
        }
        match self.value {
            Value::Num(value) => floating(*value, 0.0),
            Value::Int(value) => Element(value.clone().into(), 0.0),
            Value::Complex(real, imag) => floating(*real, *imag),
            Value::Tensor(value) => Element(
                value
                    .numeric_value_at(index)
                    .expect("admitted numeric input"),
                0.0,
            ),
            Value::ComplexTensor(value) => {
                let (real, imag) = value
                    .numeric_value_at(index)
                    .expect("admitted complex input");
                Element(real, imag.materialize_f64())
            }
            Value::SparseTensor(value) => {
                let row = index % value.rows;
                let col = index / value.rows;
                let start = value.col_ptrs[col];
                let end = value.col_ptrs[col + 1];
                let Ok(offset) = value.row_indices[start..end].binary_search(&row) else {
                    let zero = match self.dtype {
                        NumericDType::F32 => NumericScalar::F32(0.0),
                        NumericDType::F64 => NumericScalar::F64(0.0),
                        _ => NumericScalar::I8(0),
                    };
                    return Element(zero, 0.0);
                };
                let slot = start + offset;
                if let Some(real) = value.numeric_value_at(slot) {
                    Element(real, 0.0)
                } else if let Some(ComplexElement(real, imag)) = value.complex_value_at(slot) {
                    floating(real, imag)
                } else {
                    unreachable!("admitted sparse numeric storage")
                }
            }
            _ => unreachable!("admitted operand"),
        }
    }
}

fn option_text(
    value: &Value,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<runmat_value::Utf8Text> {
    if !matches!(
        value,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    ) {
        return Err(invalid(
            "tolerance levels and option names must be scalar text",
        ));
    }
    crate::call::argument_text::convert(value, runtime)
}

fn parse_tolerance(
    runtime: Option<&RuntimeContext>,
    args: &crate::call::BuiltinArguments,
    single: bool,
) -> BuiltinResult<Tolerance> {
    let levels = if single {
        [5e-7, 1e-6, 1e-4, 1e-2]
    } else {
        [1e-15, 1e-12, 1e-8, 1e-3]
    };
    if args.len() <= 3 {
        let value = if let Some(level) = args.get(2) {
            let level = option_text(level, runtime)?;
            ["verytight", "tight", "loose", "veryloose"]
                .iter()
                .position(|name| name.eq_ignore_ascii_case(level.as_str()))
                .map(|index| levels[index])
                .ok_or_else(|| invalid("unknown tolerance level"))?
        } else {
            levels[0]
        };
        return Ok(Tolerance {
            absolute: value,
            relative: value,
        });
    }
    let (mut absolute, mut relative) = (None, None);
    for index in (2..args.len()).step_by(2) {
        let name = option_text(&args[index], runtime)?;
        let value = match &args[index + 1] {
            Value::Num(value) => Some(*value),
            Value::Tensor(value)
                if value.len() == 1
                    && matches!(value.numeric_dtype(), NumericDType::F32 | NumericDType::F64) =>
            {
                value
                    .numeric_value_at(0)
                    .map(NumericScalar::materialize_f64)
            }
            Value::SparseTensor(value)
                if value.rows == 1
                    && value.cols == 1
                    && !value.is_complex()
                    && matches!(
                        value.numeric_dtype(),
                        Some(NumericDType::F32 | NumericDType::F64)
                    ) =>
            {
                Some(
                    value
                        .numeric_value_at(0)
                        .map_or(0.0, NumericScalar::materialize_f64),
                )
            }
            _ => None,
        }
        .ok_or_else(|| invalid("tolerances must be real single or double scalars"))?;
        if name.as_str().eq_ignore_ascii_case("AbsoluteTolerance") {
            if absolute.is_some() || value.is_nan() || value < 0.0 {
                return Err(invalid(
                    "AbsoluteTolerance must be specified once as a nonnegative scalar",
                ));
            }
            absolute = Some(value);
        } else if name.as_str().eq_ignore_ascii_case("RelativeTolerance") {
            if relative.is_some() || !(0.0..1.0).contains(&value) {
                return Err(invalid(
                    "RelativeTolerance must be specified once in [0, 1)",
                ));
            }
            relative = Some(value);
        } else {
            return Err(invalid("expected AbsoluteTolerance or RelativeTolerance"));
        }
    }
    Ok(Tolerance {
        absolute: absolute.unwrap_or(0.0),
        relative: relative.unwrap_or(0.0),
    })
}

fn invalid(message: impl AsRef<str>) -> RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {}", message.as_ref()))
        .with_builtin(NAME)
        .with_identifier("RunMat:isapprox:InvalidArgument")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

fn allocation(runtime: Option<&RuntimeContext>, cause: HostAllocationError) -> RuntimeError {
    let mut error = host_allocation_runtime_error(
        runtime,
        "RunMat:isapprox:AllocationFailed",
        "isapprox: host logical output admission failed",
        cause,
    );
    error.gpu_gather_retry = GpuGatherRetry::Never;
    error
}
