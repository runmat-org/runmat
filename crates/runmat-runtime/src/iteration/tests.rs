use std::rc::Rc;

use futures::executor::block_on;
use runmat_value::{CellArray, IntValue, IntegerStorage, Tensor, Value};

use super::ForColumnIterator;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;

fn collect(source: Value) -> Vec<crate::execution::RootedValue> {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    block_on(runtime.scope(async move {
        let mut columns = ForColumnIterator::new(source).await.unwrap();
        let mut values = Vec::new();
        while let Some(value) = columns.next().await.unwrap() {
            values.push(value);
        }
        values
    }))
}

#[test]
fn double_range_binds_the_colon_elements_without_materializing() {
    let cases: &[(f64, Option<f64>, f64)] = &[
        (1.0, None, 5.0),
        (0.0, Some(0.1), 1.0),
        (1.0, Some(-0.25), -1.0),
        (5.0, None, 1.0),
        (1.0, Some(0.0), 3.0),
        (1.0, None, 1.0 + f64::EPSILON),
        (-3.5, Some(1.5), 4.0),
    ];
    for &(start, step, stop) in cases {
        let mut arguments = vec![Value::Num(start)];
        arguments.extend(step.map(Value::Num));
        arguments.push(Value::Num(stop));
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let materialized = block_on(
            runtime.scope(async move { crate::call_builtin_async("colon", &arguments).await }),
        )
        .unwrap();
        let expected = collect(materialized.value().clone())
            .into_iter()
            .map(|value| match value.value() {
                Value::Num(value) => value.to_bits(),
                other => panic!("colon column is not a double scalar: {other:?}"),
            })
            .collect::<Vec<_>>();
        let step_value = step.map(Value::Num);
        let mut range = ForColumnIterator::real_double_range(
            &Value::Num(start),
            step_value.as_ref(),
            &Value::Num(stop),
        )
        .unwrap()
        .expect("double operands form a progression");
        let mut actual = Vec::new();
        while let Some(Ok(Some(value))) = range.next_ready() {
            match value.value() {
                Value::Num(value) => actual.push(value.to_bits()),
                other => panic!("range column is not a double scalar: {other:?}"),
            }
        }
        assert_eq!(actual, expected, "{start}:{step:?}:{stop}");
        assert!(matches!(range.next_ready(), Some(Ok(None))));
    }
    assert!(ForColumnIterator::real_double_range(
        &Value::Int(IntValue::I8(1)),
        None,
        &Value::Num(3.0)
    )
    .unwrap()
    .is_none());
    assert!(ForColumnIterator::real_double_range(
        &Value::Num(1.0),
        None,
        &Value::Num(f64::INFINITY)
    )
    .is_err());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn iterable_and_returned_column_retain_nested_handles() {
    runmat_gc::gc_test_context(|| {
        let initial = runmat_gc::gc_allocate_rooted(Value::String("column".into()))
            .expect("allocate column payload");
        let handle = initial.handle();
        let source = Value::Cell(
            CellArray::new_with_shape(
                vec![Value::HandleObject(runmat_value::HandleRef {
                    class_name: "IterationPayload".into(),
                    target: handle,
                    valid: true,
                })],
                vec![1, 1],
            )
            .expect("iterable container"),
        );
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        block_on(runtime.scope(async move {
            let mut iterator = ForColumnIterator::new(source)
                .await
                .expect("capture iterable");
            initial.unroot().expect("transfer to iterable owner");
            runmat_gc::gc_collect_major().expect("collect live iterable");
            assert!(runmat_gc::gc_clone_value(&handle).is_ok());
            let column = iterator
                .next()
                .await
                .expect("read column")
                .expect("one column");
            drop(iterator);
            runmat_gc::gc_collect_major().expect("collect with returned column");
            assert_eq!(
                runmat_gc::gc_clone_value(&handle).expect("column retains payload"),
                Value::String("column".into())
            );
            drop(column);
            runmat_gc::gc_collect_major().expect("collect retired column");
            assert!(runmat_gc::gc_clone_value(&handle).is_err());
        }));
    });
}

#[test]
fn iterates_dense_columns_without_losing_integer_storage() {
    let tensor = Tensor::new_integer(
        IntegerStorage::U64(vec![1_u64 << 63, u64::MAX, 7, 8]),
        vec![2, 2],
    )
    .unwrap();
    let columns = collect(Value::Tensor(tensor));
    assert_eq!(columns.len(), 2);
    let Value::Tensor(first) = columns[0].value() else {
        panic!("expected a tensor column")
    };
    assert_eq!(
        first.integer_storage(),
        Some(&IntegerStorage::U64(vec![1_u64 << 63, u64::MAX]))
    );
}

#[test]
fn iterates_cell_columns_with_matlab_paren_shape() {
    let cell = CellArray::from_column_major(
        vec![
            Value::Int(IntValue::I32(1)),
            Value::Int(IntValue::I32(2)),
            Value::Int(IntValue::I32(3)),
            Value::Int(IntValue::I32(4)),
        ],
        vec![2, 2],
    )
    .unwrap();
    let columns = collect(Value::Cell(cell));
    let Value::Cell(second) = columns[1].value() else {
        panic!("expected a cell column")
    };
    assert_eq!(second.shape, vec![2, 1]);
    assert_eq!(
        second.to_column_major(),
        vec![Value::Int(IntValue::I32(3)), Value::Int(IntValue::I32(4))]
    );
}
