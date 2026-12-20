use super::*;
#[test]
fn sequential_control_preflight_keeps_all_completion_tails() {
    let (mut body, mut tails) = (0, 0);
    include_control_quote(&mut body, &mut tails, 100, 30).unwrap();
    include_control_quote(&mut body, &mut tails, 80, 20).unwrap();
    assert_eq!(body.checked_add(tails), Some(120));
    assert!(include_control_quote(&mut body, &mut tails, 1, 2).is_err());
    let prior = (body, tails);
    assert!(include_control_quote(&mut body, &mut tails, u64::MAX, u64::MAX).is_err());
    assert_eq!(
        (body, tails),
        prior,
        "invalid quote cannot publish partial geometry"
    );
}
