use super::*;
#[test]
fn complex_loans_share_initialized_storage_and_do_not_move_the_owner() {
    let mut single = [ComplexElement(1.0f32, -2.0), ComplexElement(-0.0, 3.0)];
    let pointer = single.as_ptr().cast::<num_complex::Complex32>();
    assert_eq!(complex_f32(&single).as_ptr(), pointer);
    complex_f32_mut(&mut single)[0] = num_complex::Complex32::new(4.0, 5.0);
    assert_eq!(single[0], ComplexElement(4.0, 5.0));
    assert!(complex_f32(&single)[1].re.is_sign_negative());
    let mut double = [ComplexElement(1.0f64, -2.0)];
    let pointer = double.as_ptr().cast::<num_complex::Complex64>();
    assert_eq!(complex_f64(&double).as_ptr(), pointer);
    complex_f64_mut(&mut double)[0] = num_complex::Complex64::new(6.0, -7.0);
    assert_eq!(double[0], ComplexElement(6.0, -7.0));
    assert!(complex_f32_mut(&mut []).is_empty());
    assert!(complex_f64(&[]).is_empty());
}
