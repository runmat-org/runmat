use super::*;
use futures::executor::block_on;

#[test]
fn class_order_and_equality_hold_across_multiple_cooperative_runs() {
    let mut values = (0..(RUN * 2 + 3))
        .rev()
        .map(|value| value as f64)
        .collect::<Vec<_>>();
    values.extend([-0.0, 0.0, 1.0, f64::from_bits(1.0f64.to_bits() + 1)]);
    let classes = block_on(sort_unique(
        values,
        f64::total_cmp,
        |left, right| left == right,
        "numeric class census",
        &mut FitCooperation::new(None),
    ))
    .unwrap();
    assert_eq!(classes.len(), RUN * 2 + 4);
    assert_eq!(classes[0], 0.0);
    assert_eq!(classes[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(classes[2], f64::from_bits(1.0f64.to_bits() + 1));
    assert_eq!(*classes.last().unwrap(), (RUN * 2 + 2) as f64);

    let text = (0..(RUN + 2))
        .rev()
        .map(|i| format!("label-{i:05}"))
        .collect();
    let ordered = block_on(sort_unique_text(text, &mut FitCooperation::new(None))).unwrap();
    assert_eq!(ordered.first().unwrap(), "label-00000");
    assert_eq!(ordered.last().unwrap(), &format!("label-{:05}", RUN + 1));
}
