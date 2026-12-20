use super::*;
use num_rational::BigRational;
use num_traits::ToPrimitive;
#[test]
fn arbitrary_initial_mesh_keeps_original_dyadic_scale_and_exact_frame_bound() {
    for mesh in [
        1.0,
        0.5,
        0.3,
        0.25,
        0.1,
        0.0625,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(3),
    ] {
        let level = Level::for_mesh(mesh).unwrap();
        let q = level.integer();
        let exact = BigRational::from_float(mesh).unwrap();
        let bound = &exact * BigRational::from_integer(&q * &q);
        assert!(bound <= BigRational::one());
        assert!(&bound * BigRational::from_integer(BigInt::from(4)) > BigRational::one());
        assert_eq!(
            BigRational::from_float(q.to_f64().unwrap()).unwrap(),
            BigRational::from_integer(q)
        );
    }
    assert_eq!(Level::for_mesh(0.1).unwrap().integer(), BigInt::from(2));
    assert_eq!(Level::for_mesh(f64::from_bits(1)).unwrap().bits(), 537);
    assert!(Level::for_mesh(0.0).is_err());
    assert!(Level::for_mesh(f64::INFINITY).is_err());
}
