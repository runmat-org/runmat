use super::{checked_matrix_dims, checked_vector_elements};

#[test]
fn structural_admission_is_checked_and_does_not_flatten_nd_inputs() {
    assert_eq!(checked_vector_elements(&[]), Some(1));
    assert_eq!(checked_vector_elements(&[1, 4]), Some(4));
    assert_eq!(checked_vector_elements(&[4, 1, 1]), Some(4));
    assert_eq!(checked_vector_elements(&[1, 1, 4]), None);
    assert_eq!(checked_vector_elements(&[2, 2]), None);
    assert_eq!(checked_vector_elements(&[0, 4]), Some(0));
    assert_eq!(checked_vector_elements(&[usize::MAX, 2]), None);
    assert_eq!(checked_matrix_dims(&[2, 3, 1]), Some((2, 3)));
    assert_eq!(checked_matrix_dims(&[2, 3, 2]), None);
    assert_eq!(checked_matrix_dims(&[usize::MAX, 2]), None);
}
