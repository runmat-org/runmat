use super::*;
use crate::builtins::common::{gpu_helpers, test_support};
use futures::executor::block_on;
use runmat_value::{ComplexTensor, IntegerStorage, Tensor};

fn run(value: Value) -> Value {
    block_on(isfinite_builtin(value)).expect("isfinite should succeed")
}

fn logical_bits(value: Value) -> Vec<u8> {
    match value {
        Value::Bool(value) => vec![u8::from(value)],
        Value::LogicalArray(value) => value.data.to_vec(),
        other => panic!("expected a logical result, got {other:?}"),
    }
}

#[test]
fn classifies_scalars_dense_complex_and_integer_storage() {
    let matrix = runmat_value::SparseTensor::new_complex(
        3,
        1,
        vec![0, 2],
        vec![0, 2],
        vec![(1., 0.), (0., f64::NAN)],
    )
    .unwrap();
    assert_eq!(
        logical_bits(run(Value::SparseTensor(matrix))),
        vec![1, 1, 0]
    );
    assert_eq!(run(Value::Num(1.0)), Value::Bool(true));
    assert_eq!(run(Value::Num(f64::NAN)), Value::Bool(false));
    assert_eq!(run(Value::Num(f64::INFINITY)), Value::Bool(false));

    let dense = Tensor::new(vec![1.0, f64::NAN, f64::INFINITY], vec![1, 3]).expect("tensor");
    assert_eq!(logical_bits(run(Value::Tensor(dense))), vec![1, 0, 0]);

    let complex = ComplexTensor::new(vec![(1.0, 2.0), (f64::INFINITY, 0.0)], vec![1, 2])
        .expect("complex tensor");
    assert_eq!(logical_bits(run(Value::ComplexTensor(complex))), vec![1, 0]);

    let integer = Tensor::new_integer(IntegerStorage::U64(vec![0, u64::MAX]), vec![1, 2])
        .expect("integer tensor");
    assert_eq!(logical_bits(run(Value::Tensor(integer))), vec![1, 1]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn isfinite_scalarizes_one_element_tensor_but_keeps_rank_one_mask() {
    let scalar = Tensor::new(vec![1.0], Vec::new()).expect("rank-zero tensor");
    assert_eq!(run(Value::Tensor(scalar)), Value::Bool(true));

    let vector = Tensor::new(vec![1.0, f64::NAN], vec![2]).expect("rank-one tensor");
    let Value::LogicalArray(mask) = run(Value::Tensor(vector)) else {
        panic!("rank-one result must be a logical array");
    };
    assert_eq!(mask.shape, vec![2]);
    assert_eq!(mask.data, vec![1, 0]);
}

#[test]
fn rejects_excess_outputs_with_catalog_error() {
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error = block_on(isfinite_builtin(Value::Num(1.0))).expect_err("two outputs must fail");
    assert_eq!(error.identifier(), Some("RunMat:isfinite:TooManyOutputs"));
}

#[test]
fn provider_matches_host_and_preserves_residency() {
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![1.0, f64::NAN, f64::INFINITY], vec![1, 3]).expect("tensor");
        let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("upload");
        let output = run(Value::GpuTensor(handle));
        assert!(matches!(output, Value::GpuTensor(_)));
        let gathered = test_support::gather(output).expect("gather");
        assert_eq!(
            gathered
                .into_numeric_storage()
                .expect("logical storage")
                .materialize_f64(),
            vec![1.0, 0.0, 0.0]
        );
    });
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_matches_host_and_preserves_residency() {
    let _guard = test_support::accel_test_lock();
    runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .expect("register WGPU provider");
    let provider = runmat_accelerate_api::provider().expect("WGPU provider");
    let _provider_guard = runmat_accelerate_api::ThreadProviderGuard::set(Some(provider));
    let tensor = Tensor::new(vec![1.0, f64::NAN, f64::INFINITY], vec![1, 3]).expect("tensor");
    let handle = gpu_helpers::upload_tensor(provider, &tensor).expect("upload");
    let output = run(Value::GpuTensor(handle));
    assert!(matches!(output, Value::GpuTensor(_)));
    let gathered = test_support::gather(output).expect("gather");
    assert_eq!(
        gathered
            .into_numeric_storage()
            .expect("logical storage")
            .materialize_f64(),
        vec![1.0, 0.0, 0.0]
    );
}
