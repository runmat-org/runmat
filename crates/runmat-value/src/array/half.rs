//! Host storage and conversion for the intrinsic half-precision value object.
//! The components use IEEE 754 binary16; the containing array preserves its
//! existing column-major dimensions and real/complex storage form.

use super::BorrowedShapeAdmission;
use crate::{
    exact_capacity_vec_with, ComplexElement, ComplexTensor, ExactArrayClaimPromotionError,
    ExactArrayStorage, ExactHostAllocationPermit,
    ExactHostNumericAllocationError as AllocationError, LogicalArray, NumericScalar, SharedShape,
    Tensor, Value,
};
use runmat_types::{standard, StaticClassIdentity};

/// One IEEE 754 binary16 component. Explicit bit ingress preserves
/// both zero signs and all NaN encodings for future typed codecs.
#[derive(Clone, Copy, Debug, Default)]
#[repr(transparent)]
pub struct Binary16(u16);

impl Binary16 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(0x3c00);
    pub const INFINITY: Self = Self(0x7c00);

    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    pub const fn to_bits(self) -> u16 {
        self.0
    }

    pub const fn is_zero(self) -> bool {
        self.0 & 0x7fff == 0
    }

    pub const fn is_nan(self) -> bool {
        self.0 & 0x7fff > 0x7c00
    }

    pub const fn is_infinite(self) -> bool {
        self.0 & 0x7fff == 0x7c00
    }

    pub const fn is_finite(self) -> bool {
        self.0 & 0x7c00 != 0x7c00
    }

    /// Positive IEEE spacing at the magnitude of this component. Both zero
    /// signs and the subnormal binade have the least positive spacing.
    pub const fn spacing(self) -> Self {
        let exponent = (self.0 >> 10) & 0x1f;
        match exponent {
            0 => Self(1),
            1..=10 => Self(1 << (exponent - 1)),
            31 => Self(0x7e00),
            _ => Self((exponent - 10) << 10),
        }
    }

    /// Round all 53 significand bits directly to binary16, round-to-nearest
    /// ties-to-even. No intermediate single rounding or host FP mode is used.
    pub const fn from_f64(value: f64) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 48) as u16) & 0x8000;
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let fraction = bits & ((1 << 52) - 1);
        if exponent == 1024 {
            return if fraction == 0 {
                Self(sign | 0x7c00)
            } else {
                // Quiet a NaN on conversion and retain the high payload bits.
                Self(sign | 0x7e00 | ((fraction >> 42) as u16))
            };
        }
        if exponent > 15 {
            return Self(sign | 0x7c00);
        }
        if exponent < -25 {
            // Includes binary64 subnormals, zeros and values strictly
            // below half the least positive binary16 subnormal.
            return Self(sign);
        }
        let significand = (1 << 52) | fraction;
        let magnitude = if exponent < -14 {
            // A subnormal's stored integer is the count of 2^-24 units.
            round_shift_even(significand, (28 - exponent) as u32)
        } else {
            // Include the implicit leading bit in the rounded addend so
            // that carry naturally reaches the next exponent (or infinity).
            (((exponent + 14) as u16) << 10) + round_shift_even(significand, 42)
        };
        Self(sign | magnitude)
    }

    pub fn from_f32(value: f32) -> Self {
        // Binary64 widening is exact for every finite binary32 value.
        Self::from_f64(f64::from(value))
    }

    pub fn from_numeric(value: NumericScalar) -> Self {
        match value {
            NumericScalar::F64(number) => Self::from_f64(number),
            NumericScalar::F32(number) => Self::from_f32(number),
            integer => Self::from_integer(
                integer
                    .into_int_value()
                    .expect("remaining classes are integers")
                    .to_i128(),
            ),
        }
    }

    fn from_integer(value: i128) -> Self {
        // Every integer that can round to finite binary16 is exactly
        // representable as binary64. Classify overflow before narrowing.
        if value >= 65_520 {
            return Self::INFINITY;
        }
        if value <= -65_520 {
            return Self(0xfc00);
        }
        Self::from_f64(f64::from(value as i32))
    }

    /// Widen the component exactly, keeping its original zero sign.
    pub fn to_f64(self) -> f64 {
        let sign = u64::from(self.0 & 0x8000) << 48;
        let fraction = u64::from(self.0 & 0x03ff);
        let exponent = u64::from((self.0 >> 10) & 0x001f);
        let magnitude = match exponent {
            0 => {
                const SUBNORMAL_UNIT: f64 = f64::from_bits((1023_u64 - 24) << 52);
                ((fraction as f64) * SUBNORMAL_UNIT).to_bits()
            }
            31 => (0x7ff_u64 << 52) | (fraction << 42),
            _ => ((exponent + (1023 - 15)) << 52) | (fraction << 42),
        };
        f64::from_bits(sign | magnitude)
    }

    pub fn to_f32(self) -> f32 {
        self.to_f64() as f32
    }
}

impl std::ops::Neg for Binary16 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self(self.0 ^ 0x8000)
    }
}

impl std::ops::Add for Binary16 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        self.rounded_additive(rhs, |left, right| left + right)
    }
}

impl std::ops::Sub for Binary16 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self.rounded_additive(rhs, |left, right| left - right)
    }
}

impl Binary16 {
    fn rounded_additive(self, rhs: Self, apply: impl FnOnce(f64, f64) -> f64) -> Self {
        // Preserve the first NaN's payload and sign, quieting signaling NaNs.
        // Invalid operations on infinities return a deterministic quiet NaN.
        for operand in [self, rhs] {
            if operand.is_nan() {
                return Self(operand.0 | 0x0200);
            }
        }
        // Every finite half component is an integer multiple of 2^-24.
        // The sum/difference of two such components needs at most 41
        // significand bits, so binary64 is exact before the one half round.
        let result = apply(self.to_f64(), rhs.to_f64());
        if result.is_nan() {
            Self(0x7e00)
        } else {
            Self::from_f64(result)
        }
    }
}

impl PartialEq for Binary16 {
    fn eq(&self, other: &Self) -> bool {
        !self.is_nan() && !other.is_nan() && (self.0 == other.0 || (self.0 | other.0) & 0x7fff == 0)
    }
}

const fn round_shift_even(significand: u64, shift: u32) -> u16 {
    let whole = significand >> shift;
    let remainder = significand & ((1 << shift) - 1);
    let midpoint = 1 << (shift - 1);
    (whole + (remainder > midpoint || (remainder == midpoint && whole & 1 != 0)) as u64) as u16
}

#[derive(Clone, Debug, PartialEq)]
enum Payload {
    Real(ExactArrayStorage<Binary16>),
    Complex(ExactArrayStorage<ComplexElement<Binary16>>),
}

/// Lossless host representation of one shaped half object.
/// This does not publish a language constructor or select arithmetic rules.
#[derive(Clone, Debug, PartialEq)]
pub struct HalfArray {
    shape: SharedShape,
    payload: Payload,
}

impl HalfArray {
    pub const CLASS: StaticClassIdentity = standard::HALF;

    /// Validate and count the elements before preparing binary16 backing.
    pub fn shape_element_count(shape: &[usize]) -> Result<usize, AllocationError> {
        checked_len(shape)
    }

    /// Publish exact components produced by an existing shaped array owner.
    /// Nonempty storage must share its backing so aliases cannot duplicate it.
    pub fn from_shared_real(
        shape: SharedShape,
        values: ExactArrayStorage<Binary16>,
    ) -> Result<Self, AllocationError> {
        Self::from_shared(shape, values, Payload::Real)
    }

    pub fn from_shared_complex(
        shape: SharedShape,
        values: ExactArrayStorage<ComplexElement<Binary16>>,
    ) -> Result<Self, AllocationError> {
        Self::from_shared(shape, values, Payload::Complex)
    }

    fn from_shared<T>(
        shape: SharedShape,
        values: ExactArrayStorage<T>,
        payload: impl FnOnce(ExactArrayStorage<T>) -> Payload,
    ) -> Result<Self, AllocationError> {
        if checked_len(&shape)? != values.len() {
            return Err(AllocationError::LayoutOverflow);
        }
        let _unclaimed = values
            .unclaimed_shared_bytes()
            .map_err(|_| AllocationError::UnsupportedClass)?;
        Ok(Self {
            shape,
            payload: payload(values),
        })
    }

    /// Convert existing dense host numeric/logical storage directly.
    /// Sparse, device and unrelated objects stay with their existing owners.
    pub fn from_value_unbounded(source: &Value) -> Result<Self, AllocationError> {
        HalfArraySource::select(source)?.convert(None)
    }

    /// Quote exactly the retained shape and payload bytes. Claims themselves
    /// have the overhead supplied by the selected permit owner.
    pub fn requested_bytes(shape: &[usize], complex: bool) -> Result<usize, AllocationError> {
        let len = checked_len(shape)?;
        let payload = if complex {
            ExactArrayStorage::<ComplexElement<Binary16>>::requested_bytes(len)?
        } else {
            ExactArrayStorage::<Binary16>::requested_bytes(len)?
        };
        SharedShape::requested_bytes_for_rank(shape.len())?
            .checked_add(payload)
            .ok_or(AllocationError::LayoutOverflow)
    }

    /// Convert into physically admitted final owners, with no temporary
    /// numeric copy. Admission precedes each new allocation.
    pub fn try_from_value_exact(
        source: &Value,
        permit: &dyn ExactHostAllocationPermit,
    ) -> Result<Self, AllocationError> {
        HalfArraySource::select(source)?.convert(Some(permit))
    }

    pub fn shape(&self) -> &[usize] {
        self.shape.as_slice()
    }

    pub fn shared_shape(&self) -> SharedShape {
        self.shape.clone()
    }

    /// Replace only the shape owner. The existing immutable payload keeps its
    /// real or complex representation and every stored binary16 component.
    pub fn reshape_with_shared_shape(&mut self, shape: SharedShape) -> Result<(), AllocationError> {
        if checked_len(&shape)? != self.len() {
            return Err(AllocationError::LayoutOverflow);
        }
        self.shape = shape;
        Ok(())
    }

    /// Charge an existing ordinary shared payload only when it has not
    /// already retained a claim. The source shape is outside this quote.
    pub fn unclaimed_payload_bytes(&self) -> Result<Option<usize>, AllocationError> {
        match &self.payload {
            Payload::Real(values) => values.unclaimed_shared_bytes(),
            Payload::Complex(values) => values.unclaimed_shared_bytes(),
        }
        .map_err(payload_claim_error)
    }

    /// Finite shape-only views attach a claim to the original shared
    /// backing, so no binary16 copy or second data owner is required.
    pub fn try_promote_payload_claim(
        &self,
        permit: &dyn ExactHostAllocationPermit,
    ) -> Result<(), AllocationError> {
        match &self.payload {
            Payload::Real(values) => values.try_promote_shared_claim(permit),
            Payload::Complex(values) => values.try_promote_shared_claim(permit),
        }
        .map_err(payload_claim_error)
    }

    pub fn len(&self) -> usize {
        match &self.payload {
            Payload::Real(values) => values.len(),
            Payload::Complex(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_real(&self) -> bool {
        matches!(&self.payload, Payload::Real(_))
    }

    pub fn as_real_slice(&self) -> Option<&[Binary16]> {
        match &self.payload {
            Payload::Real(values) => Some(values.as_slice()),
            Payload::Complex(_) => None,
        }
    }

    pub fn as_complex_slice(&self) -> Option<&[ComplexElement<Binary16>]> {
        match &self.payload {
            Payload::Real(_) => None,
            Payload::Complex(values) => Some(values.as_slice()),
        }
    }

    pub(crate) fn is_admitted(&self) -> bool {
        self.shape.is_admitted()
            && self
                .unclaimed_payload_bytes()
                .is_ok_and(|quote| quote.is_none())
    }
}

fn payload_claim_error(error: ExactArrayClaimPromotionError) -> AllocationError {
    match error {
        ExactArrayClaimPromotionError::UnsharedBacking => AllocationError::UnsupportedClass,
        ExactArrayClaimPromotionError::Allocation(error) => error,
    }
}

enum Source<'a> {
    Scalar(NumericScalar),
    Logical(bool),
    ComplexScalar(f64, f64),
    NumericArray(&'a Tensor),
    LogicalArray(&'a LogicalArray),
    ComplexArray(&'a ComplexTensor),
    Half(&'a HalfArray),
}

/// One checked dense input for the half converter. Its borrow carries no
/// allocation authority. A suspending caller must keep the input rooted.
pub struct HalfArraySource<'a>(Source<'a>);

impl<'a> HalfArraySource<'a> {
    pub fn select(value: &'a Value) -> Result<Self, AllocationError> {
        let source = Self(match value {
            Value::Num(value) => Source::Scalar(NumericScalar::F64(*value)),
            Value::Int(value) => Source::Scalar(value.clone().into()),
            Value::Bool(value) => Source::Logical(*value),
            Value::Complex(re, im) => Source::ComplexScalar(*re, *im),
            Value::Tensor(value) => Source::NumericArray(value),
            Value::LogicalArray(value) => Source::LogicalArray(value),
            Value::ComplexTensor(value) => {
                value
                    .validate_shape()
                    .map_err(|_| AllocationError::LayoutOverflow)?;
                Source::ComplexArray(value)
            }
            Value::Object(value) => Source::Half(
                value
                    .half_array()
                    .ok_or(AllocationError::UnsupportedClass)?,
            ),
            _ => return Err(AllocationError::UnsupportedClass),
        });
        if checked_len(source.shape())? != source.len() {
            return Err(AllocationError::LayoutOverflow);
        }
        Ok(source)
    }

    pub fn shape(&self) -> &[usize] {
        match &self.0 {
            Source::Scalar(_) | Source::Logical(_) | Source::ComplexScalar(_, _) => &[1, 1],
            Source::NumericArray(value) => value.shape(),
            Source::LogicalArray(value) => value.shape.as_slice(),
            Source::ComplexArray(value) => value.shape(),
            Source::Half(value) => value.shape(),
        }
    }

    pub fn len(&self) -> usize {
        match &self.0 {
            Source::Scalar(_) | Source::Logical(_) | Source::ComplexScalar(_, _) => 1,
            Source::NumericArray(value) => value.len(),
            Source::LogicalArray(value) => value.len(),
            Source::ComplexArray(value) => value.len(),
            Source::Half(value) => value.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_real(&self) -> bool {
        match &self.0 {
            Source::ComplexScalar(_, _) | Source::ComplexArray(_) => false,
            Source::Half(value) => value.is_real(),
            _ => true,
        }
    }

    /// Read one binary16 element in column-major order using the original
    /// numeric class's value, with no intermediate rounded array.
    pub fn real_at(&self, index: usize) -> Option<Binary16> {
        let logical = |value| if value { Binary16::ONE } else { Binary16::ZERO };
        match &self.0 {
            Source::Scalar(value) if index == 0 => Some(Binary16::from_numeric(*value)),
            Source::Logical(value) if index == 0 => Some(logical(*value)),
            Source::NumericArray(value) => {
                value.numeric_value_at(index).map(Binary16::from_numeric)
            }
            Source::LogicalArray(value) => value.data.get(index).map(|&value| logical(value != 0)),
            Source::Half(value) => value.as_real_slice()?.get(index).copied(),
            _ => None,
        }
    }

    pub fn complex_at(&self, index: usize) -> Option<ComplexElement<Binary16>> {
        match &self.0 {
            Source::ComplexScalar(re, im) if index == 0 => Some(ComplexElement(
                Binary16::from_f64(*re),
                Binary16::from_f64(*im),
            )),
            Source::ComplexArray(value) => {
                let (re, im) = value.numeric_value_at(index)?;
                Some(ComplexElement(
                    Binary16::from_numeric(re),
                    Binary16::from_numeric(im),
                ))
            }
            Source::Half(value) => value.as_complex_slice()?.get(index).copied(),
            _ => None,
        }
    }

    fn convert(
        self,
        permit: Option<&dyn ExactHostAllocationPermit>,
    ) -> Result<HalfArray, AllocationError> {
        if let Source::Half(value) = &self.0 {
            if permit.is_none() {
                return Ok((**value).clone());
            }
        }
        let len = self.len();
        let shape = match permit {
            Some(permit) => SharedShape::new_admitted_from_slice(self.shape(), permit)?,
            None => SharedShape::new_unmanaged(self.shape().to_vec()),
        };
        let payload = if self.is_real() {
            Payload::Real(collect(len, permit, |index| {
                self.real_at(index).expect("validated real extent")
            })?)
        } else {
            Payload::Complex(collect(len, permit, |index| {
                self.complex_at(index).expect("validated complex extent")
            })?)
        };
        Ok(HalfArray { shape, payload })
    }
}

fn checked_len(shape: &[usize]) -> Result<usize, AllocationError> {
    BorrowedShapeAdmission::new(shape)
        .finish_synchronously(|_| "half array dimensions overflow".to_owned())
        .map_err(|_| AllocationError::LayoutOverflow)
}

fn collect<T>(
    len: usize,
    permit: Option<&dyn ExactHostAllocationPermit>,
    mut value: impl FnMut(usize) -> T,
) -> Result<ExactArrayStorage<T>, AllocationError> {
    if let Some(permit) = permit {
        let mut builder = ExactArrayStorage::try_begin(len, permit)?;
        for index in 0..len {
            builder
                .try_push(value(index))
                .map_err(|_| AllocationError::LayoutOverflow)?;
        }
        builder
            .try_finish()
            .map_err(|_| AllocationError::LayoutOverflow)
    } else if len == 0 {
        Ok(ExactArrayStorage::empty())
    } else {
        Ok(ExactArrayStorage::shared_unbounded(
            exact_capacity_vec_with(len, value)?,
        ))
    }
}

#[cfg(test)]
mod tests;
