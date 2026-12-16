use super::*;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn prepared_receiver_keeps_nested_handles_until_retirement() {
    runmat_gc::gc_test_context(|| {
        let initial = runmat_gc::gc_allocate_rooted(Value::String("receiver".into()))
            .expect("allocate receiver payload");
        let handle = initial.handle();
        let source = Value::Cell(
            runmat_value::CellArray::new_with_shape(
                vec![Value::HandleObject(runmat_value::HandleRef {
                    class_name: "PreparedReceiverPayload".into(),
                    target: handle,
                    valid: true,
                })],
                vec![1, 1],
            )
            .expect("receiver container"),
        );
        let prepared = pollster::block_on(prepare_subscript_receiver(
            source,
            None,
            ObjectAccessContext::default(),
        ))
        .expect("prepare receiver");
        initial.unroot().expect("transfer to prepared receiver");
        runmat_gc::gc_collect_major().expect("collect with live receiver");
        assert_eq!(
            runmat_gc::gc_clone_value(&handle).expect("receiver keeps payload"),
            Value::String("receiver".into())
        );
        let end = pollster::block_on(resolve_subscript_end(&prepared, 0, 1))
            .expect("resolve container extent");
        assert_eq!(end.value(), &Value::Num(1.0));
        drop(end);
        drop(prepared);
        runmat_gc::gc_collect_major().expect("collect retired receiver");
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn prepared_receiver_shape_keeps_low_rank_numeric_metadata() {
    for shape in [Vec::new(), vec![2]] {
        let count = shape.iter().product::<usize>();
        let real =
            Value::Tensor(runmat_value::Tensor::new(vec![1.0; count], shape.clone()).unwrap());
        let complex = Value::ComplexTensor(
            runmat_value::ComplexTensor::new(vec![(1.0, 2.0); count], shape.clone()).unwrap(),
        );
        assert_eq!(
            crate::builtins::common::shape::stored_dimensions_borrowed(&real).as_slice(),
            shape
        );
        assert_eq!(
            crate::builtins::common::shape::stored_dimensions_borrowed(&complex).as_slice(),
            shape
        );
    }
}
