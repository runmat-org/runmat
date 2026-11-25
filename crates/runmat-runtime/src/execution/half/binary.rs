//! Ordinary selected elementwise arithmetic (plus, minus, times, rdivide,
//! ldivide) on two issued binary16 arrays.

use super::{
    allocation, issue_with_receipt,
    output::{capture, initialize, invalid_shape, validate, write_components},
    output_plan,
};
use crate::{
    builtins::common::broadcast::{BroadcastPlan, PreparedBroadcastPlan},
    context::{
        host_allocation::{HostAllocationError, HostAllocationReceipt},
        RuntimeContext,
    },
    execution::{CpuCooperationBudget, RootedValue},
    BuiltinResult, RuntimeError,
};
use runmat_builtins::{
    BuiltinErrorDescriptor, LDIVIDE_ERROR_INVALID_ARGUMENT, LDIVIDE_ERROR_INVALID_INPUT,
    LDIVIDE_ERROR_SIZE_MISMATCH, MINUS_ERROR_INVALID_ARGUMENT, MINUS_ERROR_INVALID_INPUT,
    MINUS_ERROR_SIZE_MISMATCH, PLUS_ERROR_INVALID_ARGUMENT, PLUS_ERROR_INVALID_INPUT,
    PLUS_ERROR_SIZE_MISMATCH, RDIVIDE_ERROR_INVALID_ARGUMENT, RDIVIDE_ERROR_INVALID_INPUT,
    RDIVIDE_ERROR_SIZE_MISMATCH, TIMES_ERROR_INVALID_ARGUMENT, TIMES_ERROR_INVALID_INPUT,
    TIMES_ERROR_SIZE_MISMATCH,
};
use runmat_types::geometry::ConcreteBroadcastDimensions;
use runmat_value::{Binary16, ComplexElement, ExactArrayStorage, HalfArray, SharedShape, Value};

#[derive(Clone, Copy)]
pub(crate) enum HalfArithmetic {
    Add,
    Subtract,
    Multiply,
    RightDivide,
    LeftDivide,
}

impl HalfArithmetic {
    pub(crate) fn accepts(
        self,
        left: &Value,
        right: &Value,
        input_count: usize,
    ) -> BuiltinResult<bool> {
        let (left_value, right_value) = (left, right);
        let (left, right) = (issued(left).is_some(), issued(right).is_some());
        if !left && !right {
            return Ok(false);
        }
        if input_count != 2 {
            return Err(self.error(Problem::Argument, "half arithmetic requires two operands"));
        }
        if !left && !floating_host(left_value) || !right && !floating_host(right_value) {
            return Err(self.error(
                Problem::Input,
                "half arithmetic combines only with half, single or double operands",
            ));
        }
        Ok(true)
    }

    pub(crate) async fn execute(
        self,
        runtime: Option<&RuntimeContext>,
        left: &Value,
        right: &Value,
    ) -> BuiltinResult<RootedValue> {
        // A single or double operand is first converted to half (round to
        // nearest even), then the operation runs in half precision.
        let promoted_left = self.promote(runtime, left).await?;
        let promoted_right = self.promote(runtime, right).await?;
        let left = promoted_left.as_ref().map_or(left, RootedValue::value);
        let right = promoted_right.as_ref().map_or(right, RootedValue::value);
        let (left, right) = issued(left).zip(issued(right)).ok_or_else(|| {
            self.error(
                Problem::Input,
                "half arithmetic requires two issued half arrays",
            )
        })?;
        let operands = Pair {
            operation: self,
            left: Components::new(left)?,
            right: Components::new(right)?,
        };
        let captured = capture(runtime)?;
        let error = |cause| allocation(runtime, cause);
        let dimensions = ConcreteBroadcastDimensions::new(left.shape(), right.shape())
            .map_err(|cause| self.error(Problem::Size, cause))?;
        let count = dimensions
            .element_count()
            .ok_or_else(|| self.error(Problem::Size, "output cardinality exceeds usize range"))?;
        let receipt = if let Some((runtime, captured)) = runtime.zip(captured.as_ref()) {
            let rank = dimensions.rank();
            let payload = operands.payload_bytes(count).map_err(error)?;
            let shape =
                SharedShape::requested_bytes_for_rank(rank).map_err(|cause| error(cause.into()))?;
            let plan = output_plan(
                Some(runtime),
                PreparedBroadcastPlan::quoted_bytes(rank).map_err(error)?,
                payload
                    .checked_add(shape)
                    .ok_or_else(|| error(HostAllocationError::Overflow))?,
                1 + usize::from(count != 0),
            )?;
            captured.admit(runtime, plan).map_err(error)?
        } else {
            None
        };
        let check = || {
            validate(runtime, captured.as_ref())?;
            if let Some(receipt) = &receipt {
                receipt
                    .checkpoint(runtime.expect("managed half arithmetic has a runtime"))
                    .map_err(error)?;
            }
            Ok(())
        };
        check()?;
        let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
        let array = if let Some((runtime, receipt)) = runtime.zip(receipt.as_ref()) {
            let rank = dimensions.rank();
            let mut shape = receipt
                .with_output_allocation(runtime, |permit| SharedShape::begin_exact(rank, permit))
                .map_err(error)?;
            initialize(Some(runtime), budget.as_mut(), &check, rank, |axis| {
                shape
                    .try_push(
                        dimensions
                            .dimension(axis)
                            .expect("validated broadcast axis"),
                    )
                    .map_err(|_| invalid_shape())
            })
            .await?;
            let shape = shape.try_finish().map_err(|_| invalid_shape())?;
            let mut broadcast = PreparedBroadcastPlan::prepare(
                receipt,
                runtime,
                left.shape(),
                right.shape(),
                &shape,
            )
            .map_err(error)?;
            operands
                .write(
                    Some(runtime),
                    Some(receipt),
                    budget.as_mut(),
                    &check,
                    (shape, count),
                    broadcast.iter(),
                )
                .await?
        } else {
            let broadcast = BroadcastPlan::new(left.shape(), right.shape())
                .map_err(|cause| self.error(Problem::Size, cause))?;
            let shape = SharedShape::new_unmanaged(broadcast.output_shape().to_vec());
            operands
                .write(
                    runtime,
                    None,
                    budget.as_mut(),
                    &check,
                    (shape, count),
                    broadcast.iter(),
                )
                .await?
        };
        check()?;
        let result = issue_with_receipt(runtime, receipt.as_ref(), array)?;
        let rooted = RootedValue::in_optional_context(result, runtime)?;
        check()?;
        Ok(rooted)
    }

    /// One real result. Each operation is exact or correctly rounded in
    /// binary64 (a product of two binary16 values is exact; binary64 has more
    /// than 2*11+2 significand bits, so quotient double rounding is
    /// innocuous), followed by one round to binary16.
    fn component(self, left: Binary16, right: Binary16) -> Binary16 {
        match self {
            Self::Add => left + right,
            Self::Subtract => left - right,
            Self::Multiply => rounded(left, right, |a, b| a * b),
            Self::RightDivide => rounded(left, right, |a, b| a / b),
            Self::LeftDivide => rounded(right, left, |a, b| a / b),
        }
    }

    /// One complex result. A real operand scales both components of the
    /// other (no cross terms), as in single and double arithmetic.
    fn complex_component(
        self,
        (left, left_real): (ComplexElement<Binary16>, bool),
        (right, right_real): (ComplexElement<Binary16>, bool),
    ) -> ComplexElement<Binary16> {
        let (ComplexElement(ar, ai), ComplexElement(br, bi)) = (left, right);
        match self {
            Self::Add | Self::Subtract => {
                ComplexElement(self.component(ar, br), self.component(ai, bi))
            }
            Self::Multiply if right_real => ComplexElement(
                self.component(ar, br),
                self.component(ai, br),
            ),
            Self::Multiply if left_real => ComplexElement(
                self.component(ar, br),
                self.component(ar, bi),
            ),
            Self::Multiply => {
                let (a, b, c, d) = (ar.to_f64(), ai.to_f64(), br.to_f64(), bi.to_f64());
                ComplexElement(
                    narrow(a * c - b * d),
                    narrow(a * d + b * c),
                )
            }
            Self::RightDivide => complex_quotient((left, left_real), (right, right_real)),
            Self::LeftDivide => complex_quotient((right, right_real), (left, left_real)),
        }
    }

    fn error(self, kind: Problem, detail: impl std::fmt::Display) -> RuntimeError {
        let (name, descriptor): (_, &BuiltinErrorDescriptor) = match (self, kind) {
            (Self::Add, Problem::Argument) => ("plus", &PLUS_ERROR_INVALID_ARGUMENT),
            (Self::Add, Problem::Input) => ("plus", &PLUS_ERROR_INVALID_INPUT),
            (Self::Add, Problem::Size) => ("plus", &PLUS_ERROR_SIZE_MISMATCH),
            (Self::Subtract, Problem::Argument) => ("minus", &MINUS_ERROR_INVALID_ARGUMENT),
            (Self::Subtract, Problem::Input) => ("minus", &MINUS_ERROR_INVALID_INPUT),
            (Self::Subtract, Problem::Size) => ("minus", &MINUS_ERROR_SIZE_MISMATCH),
            (Self::Multiply, Problem::Argument) => ("times", &TIMES_ERROR_INVALID_ARGUMENT),
            (Self::Multiply, Problem::Input) => ("times", &TIMES_ERROR_INVALID_INPUT),
            (Self::Multiply, Problem::Size) => ("times", &TIMES_ERROR_SIZE_MISMATCH),
            (Self::RightDivide, Problem::Argument) => ("rdivide", &RDIVIDE_ERROR_INVALID_ARGUMENT),
            (Self::RightDivide, Problem::Input) => ("rdivide", &RDIVIDE_ERROR_INVALID_INPUT),
            (Self::RightDivide, Problem::Size) => ("rdivide", &RDIVIDE_ERROR_SIZE_MISMATCH),
            (Self::LeftDivide, Problem::Argument) => ("ldivide", &LDIVIDE_ERROR_INVALID_ARGUMENT),
            (Self::LeftDivide, Problem::Input) => ("ldivide", &LDIVIDE_ERROR_INVALID_INPUT),
            (Self::LeftDivide, Problem::Size) => ("ldivide", &LDIVIDE_ERROR_SIZE_MISMATCH),
        };
        let mut error = crate::build_runtime_error(format!("{}: {detail}", descriptor.message))
            .with_builtin(name)
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never);
        if let Some(identifier) = descriptor.identifier {
            error = error.with_identifier(identifier);
        }
        error.build()
    }
}

/// Round one binary64 result to binary16. A NaN operand keeps its payload
/// and sign (quieted); an invalid operation gives the default quiet NaN.
fn rounded(left: Binary16, right: Binary16, apply: impl FnOnce(f64, f64) -> f64) -> Binary16 {
    for operand in [left, right] {
        if operand.is_nan() {
            return Binary16::from_bits(operand.to_bits() | 0x0200);
        }
    }
    narrow(apply(left.to_f64(), right.to_f64()))
}

fn narrow(value: f64) -> Binary16 {
    if value.is_nan() {
        Binary16::from_bits(0x7e00)
    } else {
        Binary16::from_f64(value)
    }
}

/// numerator / denominator in binary64, rounded once per component.
fn complex_quotient(
    (numerator, _): (ComplexElement<Binary16>, bool),
    (denominator, denominator_real): (ComplexElement<Binary16>, bool),
) -> ComplexElement<Binary16> {
    let (a, b) = (numerator.0.to_f64(), numerator.1.to_f64());
    let (c, d) = (denominator.0.to_f64(), denominator.1.to_f64());
    if denominator_real {
        return ComplexElement(narrow(a / c), narrow(b / c));
    }
    // Every binary16 magnitude squared lies well inside binary64's range.
    let scale = c * c + d * d;
    ComplexElement(narrow((a * c + b * d) / scale), narrow((b * c - a * d) / scale))
}

enum Problem {
    Argument,
    Input,
    Size,
}

impl HalfArithmetic {
    async fn promote(
        self,
        runtime: Option<&RuntimeContext>,
        value: &Value,
    ) -> BuiltinResult<Option<RootedValue>> {
        if issued(value).is_some() {
            return Ok(None);
        }
        let runtime = runtime.ok_or_else(|| {
            self.error(
                Problem::Input,
                "mixed half arithmetic requires a selected runtime context",
            )
        })?;
        super::ingress::construct_with_budget(runtime, value, runtime.cpu_cooperation())
            .await
            .map(Some)
    }
}

/// Dense host single or double operands, real or complex.
fn floating_host(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Complex(..) => true,
        Value::Tensor(tensor) => tensor.as_f64_slice().is_some() || tensor.as_f32_slice().is_some(),
        Value::ComplexTensor(_) => true,
        _ => false,
    }
}

fn issued(value: &Value) -> Option<&HalfArray> {
    match value {
        Value::Object(object) => object.half_array(),
        _ => None,
    }
}

enum Components<'a> {
    Real(&'a [Binary16]),
    Complex(&'a [ComplexElement<Binary16>]),
}

impl<'a> Components<'a> {
    fn new(array: &'a HalfArray) -> BuiltinResult<Self> {
        if let Some(real) = array.as_real_slice() {
            Ok(Self::Real(real))
        } else {
            Ok(Self::Complex(
                array.as_complex_slice().ok_or_else(invalid_shape)?,
            ))
        }
    }

    fn element(&self, index: usize) -> Option<ComplexElement<Binary16>> {
        match self {
            Self::Real(values) => values
                .get(index)
                .map(|&real| ComplexElement(real, Binary16::ZERO)),
            Self::Complex(values) => values.get(index).copied(),
        }
    }
}

struct Pair<'a> {
    operation: HalfArithmetic,
    left: Components<'a>,
    right: Components<'a>,
}

impl Pair<'_> {
    fn is_complex(&self) -> bool {
        matches!(self.left, Components::Complex(_)) || matches!(self.right, Components::Complex(_))
    }

    fn payload_bytes(&self, count: usize) -> Result<usize, HostAllocationError> {
        if self.is_complex() {
            ExactArrayStorage::<ComplexElement<Binary16>>::requested_bytes(count)
        } else {
            ExactArrayStorage::<Binary16>::requested_bytes(count)
        }
        .map_err(Into::into)
    }

    async fn write(
        &self,
        runtime: Option<&RuntimeContext>,
        receipt: Option<&HostAllocationReceipt>,
        budget: Option<&mut CpuCooperationBudget>,
        check: &impl Fn() -> BuiltinResult<()>,
        (shape, count): (SharedShape, usize),
        mut indices: impl Iterator<Item = (usize, usize, usize)>,
    ) -> BuiltinResult<HalfArray> {
        // The iterator is the admitted column-major expansion, not a
        // materialized broadcast of either source.
        let mut operands = |expected_index| {
            let (index, left, right) = indices.next()?;
            if index != expected_index {
                return None;
            }
            Some((self.left.element(left)?, self.right.element(right)?))
        };
        let array = if self.is_complex() {
            let left_real = matches!(self.left, Components::Real(_));
            let right_real = matches!(self.right, Components::Real(_));
            let values = write_components(runtime, receipt, budget, check, count, |index| {
                let (left, right) = operands(index)?;
                Some(
                    self.operation
                        .complex_component((left, left_real), (right, right_real)),
                )
            })
            .await?;
            HalfArray::from_shared_complex(shape, values)
        } else {
            let values = write_components(runtime, receipt, budget, check, count, |index| {
                let (left, right) = operands(index)?;
                Some(self.operation.component(left.0, right.0))
            })
            .await?;
            HalfArray::from_shared_real(shape, values)
        };
        array.map_err(|cause| allocation(runtime, cause.into()))
    }
}
