//! Quotient-free reduction with the existing near-multiple zero compensation.
macro_rules! compensated {
    ($name:ident, $parts:ident, $apply:ident, $ty:ty, $bias:expr, $exponent_mask:expr) => {
        /// Evaluate the admitted real floating strategy without class conversion.
        pub fn $apply(a: $ty, b: $ty, kind: runmat_types::FloatingRemainderKind) -> $ty {
            let modulus = kind == runmat_types::FloatingRemainderKind::Modulus;
            if a.is_nan() || b.is_nan() {
                return <$ty>::NAN;
            }
            if b == 0.0 {
                return if modulus { a } else { <$ty>::NAN };
            }
            if a.is_infinite() {
                return <$ty>::NAN;
            }
            if a == 0.0 {
                return 0.0;
            }
            if b.is_infinite() {
                return if modulus && a.is_sign_negative() != b.is_sign_negative() {
                    b
                } else {
                    a
                };
            }
            let mut result = $name(a, b);
            if modulus && result != 0.0 && result.is_sign_negative() != b.is_sign_negative() {
                result += b;
            }
            if result == 0.0 {
                0.0
            } else {
                result
            }
        }
        pub(super) fn $name(a: $ty, b: $ty) -> $ty {
            let remainder = a % b;
            if !a.is_finite() || !b.is_finite() || b == 0.0 {
                return remainder;
            }
            // Whole-number operands have an exact remainder in their binary
            // format. Rounded products must not replace that result.
            if a.fract() == 0.0 && b.fract() == 0.0 {
                return remainder;
            }
            let (significand, exponent) = $parts(a);
            let (mut divisor, divisor_exponent) = $parts(b);
            let gap = exponent - divisor_exponent;
            let fraction_bits = <$ty>::MANTISSA_DIGITS - 1;
            if gap < 0 || gap > fraction_bits as i32 {
                return remainder;
            }
            // Compare the rounded product at a normal binary scale. This
            // gives CPU and GPU the same policy even when the operands are
            // subnormal and the device flushes arithmetic subnormals.
            for _ in 0..gap {
                divisor *= 0.5;
            }
            let candidate = (significand / divisor).round_ties_even();
            if candidate < ((1_u64 << fraction_bits) as $ty) && candidate * divisor == significand {
                return 0.0;
            }
            remainder
        }

        fn $parts(value: $ty) -> ($ty, i32) {
            let fraction_bits = <$ty>::MANTISSA_DIGITS - 1;
            let implicit = 1_u64 << fraction_bits;
            let bits = value.to_bits() as u64;
            let encoded = ((bits >> fraction_bits) & $exponent_mask) as i32;
            let mut significand = (bits & (implicit - 1)) as $ty;
            let mut exponent = encoded - $bias - fraction_bits as i32;
            if encoded == 0 {
                exponent = 1 - $bias - fraction_bits as i32;
            } else {
                significand += implicit as $ty;
            }
            while significand != 0.0 && significand < implicit as $ty {
                significand *= 2.0;
                exponent -= 1;
            }
            (significand, exponent)
        }
    };
}

compensated!(reduce_f64, parts_f64, apply_f64, f64, 1023, 2047);
compensated!(reduce_f32, parts_f32, apply_f32, f32, 127, 255);

#[cfg(test)]
mod tests;
