//! Pure numeric rounding after the owning form has validated digit controls.
//! Providers reuse these host semantics rather than copying the builtin parser.

macro_rules! floating_digits {
    ($decimal:ident, $significant:ident, $scaled:ident, $ty:ty, $maximum:expr, $subnormal:expr, $roundtrip:expr) => {
        /// Round a represented floating value to the admitted decimal count.
        pub fn $decimal(value: $ty, digits: i32) -> $ty {
            $scaled(value, i64::from(digits))
        }

        /// Round to an admitted positive number of significant digits.
        pub fn $significant(value: $ty, digits: i32) -> $ty {
            if !value.is_finite() {
                return value;
            }
            if value == 0.0 {
                return 0.0;
            }
            // A round-trip decimal representation already identifies this
            // binary value uniquely; additional digits cannot change it.
            if digits >= $roundtrip {
                return value;
            }
            let order = value.abs().log10().floor() as i64;
            $scaled(value, i64::from(digits) - 1 - order)
        }

        fn $scaled(value: $ty, digits: i64) -> $ty {
            if !value.is_finite() || value == 0.0 {
                return value;
            }
            let order = value.abs().log10().floor() as i64;
            if digits >= i64::from($roundtrip) - 1 - order {
                return value;
            }
            if digits > $subnormal {
                return value;
            }
            if digits < -$maximum {
                return (0.0 as $ty).copysign(value);
            }
            // Split only when the decimal scale itself cannot be represented.
            // This retains subnormal values without constructing 10^324.
            let first = digits.min($maximum) as i32;
            let second = (digits - i64::from(first)) as i32;
            let factor = (10.0 as $ty).powi(first.abs());
            let tail = (10.0 as $ty).powi(second);
            let scaled = if first < 0 {
                value / factor
            } else {
                (value * factor) * tail
            };
            if !scaled.is_finite() {
                // At this magnitude the requested fractional decimal quantum
                // is below the represented value's spacing; it cannot change it.
                return value;
            }
            if first < 0 {
                scaled.round() * factor
            } else {
                (scaled.round() / factor) / tail
            }
        }
    };
}

floating_digits!(decimal_f64, significant_f64, scaled_f64, f64, 308, 324, 17);
floating_digits!(decimal_f32, significant_f32, scaled_f32, f32, 38, 45, 9);

#[cfg(test)]
mod tests;
