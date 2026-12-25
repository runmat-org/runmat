use super::super::{transform_complex_tensor, TransformDirection};
use runmat_value::{ComplexStorage, ComplexTensor};

#[test]
fn forward_and_inverse_host_scalar_shapes_are_canonical() {
    for direction in [TransformDirection::Forward, TransformDirection::Inverse] {
        for shape in [vec![], vec![1], vec![1, 1]] {
            let input = ComplexTensor::new(vec![(3.25, -1.5)], shape).unwrap();
            let output =
                transform_complex_tensor(input, None, Some(1), direction, "fft-shape-test")
                    .unwrap();
            assert_eq!(output.shape(), [1, 1]);
            let ComplexStorage::F64(data) = output.complex_storage() else {
                panic!("native double")
            };
            assert_eq!((data[0].0, data[0].1), (3.25, -1.5));
        }
        for shape in [vec![2], vec![1, 2], vec![2, 1], vec![1, 1, 1]] {
            let count: usize = shape.iter().product();
            let input = ComplexTensor::new(vec![(0.0, 0.0); count], shape.clone()).unwrap();
            let output =
                transform_complex_tensor(input, None, Some(1), direction, "fft-shape-test")
                    .unwrap();
            assert_eq!(output.shape(), shape);
        }
    }
}
