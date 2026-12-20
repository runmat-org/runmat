use super::*;

#[test]
fn compare_int_is_exact_near_bounds() {
    assert_eq!(compare_int(3, 2.5), Some(Ordering::Greater));
    assert_eq!(compare_int(2, 2.5), Some(Ordering::Less));
    assert_eq!(compare_int(2, 2.0), Some(Ordering::Equal));
    assert_eq!(compare_int(-3, -2.5), Some(Ordering::Less));
    assert_eq!(
        compare_int(i64::MAX as i128, 9.223372036854776e18),
        Some(Ordering::Less)
    );
    assert_eq!(compare_int(0, f64::NAN), None);
}

#[test]
fn subject_forms_follow_the_reference_page() {
    let mut context = Context::default();
    assert_eq!(context.subject(), "input");
    context.arg_index = Some(2);
    assert_eq!(context.subject(), "input number 2");
    context.var_name = Some("Shape".into());
    assert_eq!(context.subject(), "input number 2, Shape,");
    context.arg_index = None;
    assert_eq!(context.subject(), "Shape");
}
