use super::*;
#[test]
fn linalg_projection_preserves_the_existing_first_axis_contract() {
    assert_eq!(
        reduce_first_nonsingleton(&[Some(3), Some(4)]),
        vec![Some(1), Some(4)]
    );
    assert_eq!(
        reduce_first_nonsingleton(&[Some(1), Some(4), Some(2)]),
        vec![Some(1), Some(1), Some(2)]
    );
    assert_eq!(
        reduce_first_nonsingleton(&[None, Some(4)]),
        vec![Some(1), Some(4)]
    );
    assert_eq!(reduce_first_nonsingleton(&[]), scalar_tensor_shape());
}
