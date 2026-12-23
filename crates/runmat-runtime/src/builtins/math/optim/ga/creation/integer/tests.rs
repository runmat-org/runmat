use super::*;
#[test]
fn integer_ordinals_cover_dense_and_wide_coordinates_without_rounding_or_caps() {
    let small = Interval::new(-3., 3.).unwrap();
    assert_eq!(small.span, 7);
    for offset in 0..7 {
        assert_eq!(small.sample(offset).unwrap(), offset as f64 - 3.);
    }
    let boundary = Interval::new(DENSE as f64 - 1., DENSE as f64 + 4.).unwrap();
    assert_eq!(boundary.span, 4);
    assert_eq!(
        (0..4)
            .map(|offset| boundary.sample(offset).unwrap())
            .collect::<Vec<_>>(),
        [
            DENSE as f64 - 1.,
            DENSE as f64,
            DENSE as f64 + 2.,
            DENSE as f64 + 4.
        ]
    );
    let wide = Interval::new(1e308, 1e308).unwrap();
    assert_eq!(wide.span, 1);
    assert_eq!(wide.sample(0).unwrap(), 1e308);
    let all = Interval::new(-f64::MAX, f64::MAX).unwrap();
    assert!(all.span <= 1_u128 << 64);
    assert_eq!(all.sample(0).unwrap(), -f64::MAX);
    assert_eq!(all.sample((all.span - 1) as u64).unwrap(), f64::MAX);
}
