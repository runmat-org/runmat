use super::*;

fn statistics_geometry(rows: usize, degree: usize) -> PolyfitKernelResult<SolverGeometry> {
    SolverGeometry::for_outputs(rows, degree, ProviderPolyfitOutputs::Statistics)
}

#[test]
fn rejects_arithmetic_and_byte_extents_without_allocating() {
    assert!(statistics_geometry(1, usize::MAX).is_err());
    assert!(statistics_geometry(usize::MAX, 1).is_err());
    let square_overflow_cols = 1usize << (usize::BITS / 2);
    assert!(statistics_geometry(1, square_overflow_cols - 1).is_err());
    let real_byte_overflow = isize::MAX as usize / std::mem::size_of::<f64>() + 1;
    assert!(statistics_geometry(real_byte_overflow, 0).is_err());
    let complex_byte_overflow = isize::MAX as usize / std::mem::size_of::<Complex64>() + 1;
    assert!(std::alloc::Layout::array::<f64>(complex_byte_overflow).is_ok());
    assert!(statistics_geometry(complex_byte_overflow, 0).is_err());
    let valid = statistics_geometry(2, 3).unwrap();
    assert_eq!(
        (
            valid.rows,
            valid.cols,
            valid.rectangular_len,
            valid.square_len
        ),
        (2, 4, 8, 16)
    );
}

#[test]
fn coefficient_only_geometry_does_not_admit_unrequested_square_workspace() {
    let cols = 1usize << (usize::BITS / 2);
    let degree = cols - 1;
    assert!(statistics_geometry(1, degree).is_err());
    let coefficient_only =
        SolverGeometry::for_outputs(1, degree, ProviderPolyfitOutputs::Coefficients)
            .expect("rectangular geometry fits when R is not requested");
    assert_eq!(coefficient_only.rectangular_len, cols);
    assert_eq!(coefficient_only.square_len, 0);
}
