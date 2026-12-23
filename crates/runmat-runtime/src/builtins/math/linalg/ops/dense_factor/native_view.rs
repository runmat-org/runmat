//! Borrowed ABI bridge for the two concrete supported complex scalars.
//!
//! num-complex 0.4.6 and canonical ComplexElement are repr(C) pairs of the
//! same initialized scalar. No buffer owner, allocation, release authority,
//! capacity, or lifetime is converted here. All loans are tied to the input
//! slice; mutable loans require its unique mutable borrow.
use runmat_value::ComplexElement;
use std::mem::{align_of, offset_of, size_of};

macro_rules! complex_view {
    ($scalar:ty,$shared:ident,$unique:ident) => {
        const _: () = {
            assert!(
                size_of::<ComplexElement<$scalar>>() == size_of::<num_complex::Complex<$scalar>>()
            );
            assert!(
                align_of::<ComplexElement<$scalar>>()
                    == align_of::<num_complex::Complex<$scalar>>()
            );
            assert!(
                offset_of!(ComplexElement<$scalar>, 0)
                    == offset_of!(num_complex::Complex<$scalar>, re)
            );
            assert!(
                offset_of!(ComplexElement<$scalar>, 1)
                    == offset_of!(num_complex::Complex<$scalar>, im)
            );
        };
        pub(super) fn $shared(
            values: &[ComplexElement<$scalar>],
        ) -> &[num_complex::Complex<$scalar>] {
            // SAFETY: concrete compile-time layout assertions above, both
            // scalar fields have identical validity; borrow retains length,
            // alignment, initialization, owner lifetime and shared aliasing.
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
        }
        pub(super) fn $unique(
            values: &mut [ComplexElement<$scalar>],
        ) -> &mut [num_complex::Complex<$scalar>] {
            // SAFETY: identical concrete layout/validity proof. The exclusive
            // input borrow remains exclusive for the entire returned loan.
            unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), values.len()) }
        }
    };
}
complex_view!(f32, complex_f32, complex_f32_mut);
complex_view!(f64, complex_f64, complex_f64_mut);

#[cfg(test)]
mod tests;
