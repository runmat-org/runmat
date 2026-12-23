use super::*;
use futures::executor::block_on;

#[test]
fn host_shape_overflow_rejects_without_touching_memory() {
    let err = checked_elements(usize::MAX, 2, "information matrix")
        .expect_err("element product must be checked");
    assert!(err.message().contains("dimensions overflow"));
    let err = block_on(columns(
        usize::MAX,
        2,
        "outcomes",
        &|| Ok(()),
        &mut FitCooperation::new(None),
    ))
    .expect_err("nested columns must check total cells first");
    assert!(err.message().contains("dimensions overflow"));
}
