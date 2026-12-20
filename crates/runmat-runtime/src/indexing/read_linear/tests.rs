use super::generic_index;
use futures::executor::block_on;
use runmat_value::{
    ComplexTensor, IntegerComplexStorage, IntegerStorage, SparseTensor, Tensor, Value,
};

#[test]
fn typed_linear_reads_ignore_cleared_f64_mirrors_for_all_integer_classes() {
    macro_rules! assert_read {
        ($storage:ident, $value:expr) => {{
            let tensor = Tensor::new_integer(IntegerStorage::$storage(vec![0, $value]), vec![1, 2])
                .expect("typed tensor");
            assert_eq!(
                block_on(generic_index(&Value::Tensor(tensor), &[2])).expect("typed read"),
                Value::Int(
                    IntegerStorage::$storage(vec![$value])
                        .value_at(0)
                        .expect("value")
                ),
            );
        }};
    }

    assert_read!(I8, i8::MIN);
    assert_read!(I16, i16::MAX);
    assert_read!(I32, i32::MIN);
    assert_read!(I64, i64::MAX);
    assert_read!(U8, u8::MAX);
    assert_read!(U16, u16::MAX);
    assert_read!(U32, u32::MAX);
    assert_read!(U64, u64::MAX);
}

#[test]
fn typed_complex_and_sparse_linear_reads_preserve_wide_storage() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let complex = ComplexTensor::new_integer(
        IntegerComplexStorage::new(
            IntegerStorage::I64(vec![0, i64::MIN]),
            IntegerStorage::I64(vec![0, i64::MAX]),
        )
        .expect("components"),
        vec![1, 2],
    )
    .expect("complex tensor");
    let Value::ComplexTensor(result) =
        block_on(generic_index(&Value::ComplexTensor(complex), &[2])).expect("complex read")
    else {
        panic!("typed complex read must remain typed");
    };
    assert_eq!(
        result.integer_storage().cloned(),
        Some(
            IntegerComplexStorage::new(
                IntegerStorage::I64(vec![i64::MIN]),
                IntegerStorage::I64(vec![i64::MAX]),
            )
            .expect("expected components"),
        )
    );

    let sparse = SparseTensor::new_integer(
        1,
        2,
        vec![0, 0, 1],
        vec![0],
        IntegerStorage::U64(vec![u64::MAX]),
    )
    .expect("sparse tensor");
    let Value::SparseTensor(result) =
        block_on(generic_index(&Value::SparseTensor(sparse), &[2])).expect("sparse read")
    else {
        panic!("typed sparse read must remain typed");
    };
    assert_eq!(
        result.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX]))
    );
}

#[test]
fn matlab_mode_rejects_sparse_integer_indexed_access() {
    let sparse = SparseTensor::new_integer(1, 1, vec![0, 1], vec![0], IntegerStorage::U8(vec![7]))
        .expect("sparse");
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = block_on(generic_index(&Value::SparseTensor(sparse), &[1]))
        .expect_err("MATLAB mode must reject sparse integer indexing");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:SparseIntegerExtension")
    );
}
