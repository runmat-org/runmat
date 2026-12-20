use super::*;

fn execute_values(
    program: &NumericRegionProgram,
    inputs: &[Value],
    cancellation: &CancellationToken,
) -> Result<NumericRegionExecution, &'static str> {
    let inputs = inputs.iter().collect::<Vec<_>>();
    execute(program, &inputs, cancellation)
}

#[test]
fn fuses_dense_double_chain_with_scalar_expansion() {
    let program = NumericRegionProgram {
        nodes: vec![
            NumericRegionNode::Input(0),
            NumericRegionNode::Input(1),
            NumericRegionNode::Binary {
                operation: NumericBinaryOperation::Add,
                left: 0,
                right: 1,
            },
            NumericRegionNode::Constant(2.0),
            NumericRegionNode::Binary {
                operation: NumericBinaryOperation::Multiply,
                left: 2,
                right: 3,
            },
        ],
        outputs: vec![4],
    };
    let tensor = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
    let result = execute_values(
        &program,
        &[Value::Tensor(tensor), Value::Num(1.0)],
        &runmat_execution::cancellation::CancellationSource::new().token(),
    )
    .unwrap();
    let NumericRegionExecution::Completed(outputs) = result else {
        panic!("eligible numeric region did not execute")
    };
    let Value::Tensor(output) = &outputs[0] else {
        panic!("expected dense output")
    };
    assert_eq!(output.materialize_f64(), vec![4.0, 6.0, 8.0]);
}

#[test]
fn rejects_incompatible_dense_shapes_before_publication() {
    let program = NumericRegionProgram {
        nodes: vec![
            NumericRegionNode::Input(0),
            NumericRegionNode::Input(1),
            NumericRegionNode::Binary {
                operation: NumericBinaryOperation::Add,
                left: 0,
                right: 1,
            },
        ],
        outputs: vec![2],
    };
    let left = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
    let right = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
    assert_eq!(
        execute_values(
            &program,
            &[Value::Tensor(left), Value::Tensor(right)],
            &runmat_execution::cancellation::CancellationSource::new().token(),
        )
        .unwrap(),
        NumericRegionExecution::Ineligible
    );
}

#[test]
fn cancellation_discards_the_transactional_result() {
    let program = NumericRegionProgram {
        nodes: vec![
            NumericRegionNode::Input(0),
            NumericRegionNode::Constant(1.0),
            NumericRegionNode::Binary {
                operation: NumericBinaryOperation::Add,
                left: 0,
                right: 1,
            },
        ],
        outputs: vec![2],
    };
    let input = Tensor::new(vec![0.0; 2_048], vec![1, 2_048]).unwrap();
    let source = runmat_execution::cancellation::CancellationSource::new();
    source.cancel(runmat_execution::CancellationReason::User);
    let cancellation = source.token();
    assert_eq!(
        execute_values(&program, &[Value::Tensor(input)], &cancellation).unwrap(),
        NumericRegionExecution::Cancelled
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn preserves_scalar_array_shape() {
    let program = NumericRegionProgram {
        nodes: vec![
            NumericRegionNode::Input(0),
            NumericRegionNode::Constant(1.0),
            NumericRegionNode::Binary {
                operation: NumericBinaryOperation::Add,
                left: 0,
                right: 1,
            },
        ],
        outputs: vec![2],
    };
    for shape in [Vec::new(), vec![1], vec![1, 1]] {
        let input = Value::Tensor(Tensor::new(vec![2.0], shape.clone()).unwrap());
        assert_eq!(
            workload(&[&input]),
            Some(NumericRegionWorkload {
                elements: 1,
                output_bytes_per_value: 8,
                output_rank: Some(shape.len()),
            }),
        );
        let result = execute_values(
            &program,
            &[input],
            &runmat_execution::cancellation::CancellationSource::new().token(),
        )
        .unwrap();
        let NumericRegionExecution::Completed(outputs) = result else {
            panic!("eligible numeric region did not execute")
        };
        let Value::Tensor(output) = &outputs[0] else {
            panic!("scalar arrays must remain arrays")
        };
        assert_eq!(output.shape(), shape);
        assert_eq!(output.materialize_f64(), vec![3.0]);
    }
}
