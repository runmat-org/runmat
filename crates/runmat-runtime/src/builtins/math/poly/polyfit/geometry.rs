//! Checked allocation extents for the existing dense least-squares solver.
use super::{Complex64, PolyfitKernelError, PolyfitKernelResult, ProviderPolyfitOutputs};

pub(super) struct SolverGeometry {
    pub rows: usize,
    pub cols: usize,
    pub rectangular_len: usize,
    pub square_len: usize,
}

impl SolverGeometry {
    pub fn for_outputs(
        rows: usize,
        degree: usize,
        outputs: ProviderPolyfitOutputs,
    ) -> PolyfitKernelResult<Self> {
        let overflow = || {
            PolyfitKernelError::argument(
                "polyfit: solver geometry exceeds platform allocation limits",
            )
        };
        let cols = degree.checked_add(1).ok_or_else(overflow)?;
        let rectangular_len = rows.checked_mul(cols).ok_or_else(overflow)?;
        let square_len = if outputs.wants_statistics() {
            cols.checked_mul(cols).ok_or_else(overflow)?
        } else {
            0
        };
        // Layout checks byte addressability (including isize::MAX), not an
        // arbitrary degree cap or a promise that the allocator can satisfy it.
        for len in [rows, cols, rectangular_len, square_len] {
            std::alloc::Layout::array::<f64>(len).map_err(|_| overflow())?;
        }
        for len in [rows, cols] {
            std::alloc::Layout::array::<Complex64>(len).map_err(|_| overflow())?;
        }
        Ok(Self {
            rows,
            cols,
            rectangular_len,
            square_len,
        })
    }
}

#[cfg(test)]
#[path = "geometry_tests.rs"]
mod tests;
