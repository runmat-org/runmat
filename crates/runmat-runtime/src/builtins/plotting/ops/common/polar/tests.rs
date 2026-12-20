use super::*;
use runmat_value::{IntegerComplexStorage, IntegerStorage};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn polar_vector_evaluation_preserves_dense_rank_boundaries() {
    let scalar_theta = Tensor::new(vec![0.0], Vec::new()).unwrap();
    let scalar_rho = Tensor::new(vec![2.0], Vec::new()).unwrap();
    assert_eq!(polar_matrix_dimensions(&scalar_theta), (0, 0));
    let scalar = evaluate_theta_rho_tensors(scalar_theta, scalar_rho, "polarplot").unwrap();
    assert_eq!(scalar.len(), 1);
    assert_eq!(scalar[0].theta, vec![0.0]);
    assert_eq!(scalar[0].rho, vec![2.0]);

    let vector_theta = Tensor::new(vec![0.0, 1.0], vec![2]).unwrap();
    let vector_rho = Tensor::new(vec![2.0, 3.0], vec![2]).unwrap();
    assert_eq!(polar_matrix_dimensions(&vector_theta), (1, 2));
    let vector = evaluate_theta_rho_tensors(vector_theta, vector_rho, "polarplot").unwrap();
    assert_eq!(vector.len(), 1);
    assert_eq!(vector[0].theta, vec![0.0, 1.0]);
    assert_eq!(vector[0].rho, vec![2.0, 3.0]);
}

#[test]
fn tensor_columns_read_typed_integer_storage_exactly() {
    let tensor = Tensor::new_integer(
        runmat_value::IntegerStorage::I16(vec![1, 2, 3, 4]),
        vec![2, 2],
    )
    .unwrap();

    assert_eq!(
        tensor_columns(&tensor),
        vec![vec![1.0, 2.0], vec![3.0, 4.0]]
    );
    assert_eq!(tensor_rows(&tensor), 2);
    assert_eq!(tensor_cols(&tensor), 2);
}

#[test]
fn vector_tensor_rows_reads_typed_integer_storage_without_mirror() {
    let tensor =
        Tensor::new_integer(runmat_value::IntegerStorage::U8(vec![1, 2, 3]), vec![1, 3]).unwrap();

    assert_eq!(tensor_rows(&tensor), 3);
}

#[test]
fn complex_tensor_columns_read_typed_integer_storage_without_mirror() {
    let storage = IntegerComplexStorage::new(
        IntegerStorage::I16(vec![1, 2, 3, 4]),
        IntegerStorage::I16(vec![-1, -2, -3, -4]),
    )
    .expect("complex integer storage");
    let tensor = ComplexTensor::new_integer(storage, vec![2, 2]).expect("complex tensor");

    assert_eq!(
        complex_tensor_columns(&tensor),
        vec![
            vec![(1.0, -1.0), (2.0, -2.0)],
            vec![(3.0, -3.0), (4.0, -4.0)]
        ]
    );
}

#[test]
fn evaluate_theta_rho_reads_vector_typed_integer_storage_exactly() {
    let theta =
        Tensor::new_integer(runmat_value::IntegerStorage::I16(vec![0, 1]), vec![1, 2]).unwrap();
    let rho = Tensor::new_integer(
        runmat_value::IntegerStorage::I16(vec![10, 20, 30, 40]),
        vec![2, 2],
    )
    .unwrap();

    let evaluated = evaluate_theta_rho_tensors(theta, rho, "polarplot").unwrap();
    assert_eq!(evaluated.len(), 2);
    assert_eq!(evaluated[0].theta, vec![0.0, 1.0]);
    assert_eq!(evaluated[0].rho, vec![10.0, 20.0]);
    assert_eq!(evaluated[1].theta, vec![0.0, 1.0]);
    assert_eq!(evaluated[1].rho, vec![30.0, 40.0]);
}
