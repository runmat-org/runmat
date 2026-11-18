use runmat_builtins::DeepLearningAxisLayout;
use runmat_value::{NumericDType, Tensor};

use crate::builtins::deep_learning::model::plan::axes::AxisPlan;

use super::backward::StepGradients;
use super::{backward, execute, HostStep, HostValue};

fn axes(labels: &str, shape: &[usize]) -> AxisPlan {
    AxisPlan::new(
        DeepLearningAxisLayout::parse(labels, shape.len()).unwrap(),
        shape,
    )
    .unwrap()
}

#[test]
fn cb_sequence_preserves_axes_and_backpropagates_through_shared_kernels() {
    let input = Tensor::from_f32(vec![1., -2., 3., -4., 5., -6.], vec![2, 1, 3]).unwrap();
    let weights = Tensor::from_f32(vec![2., 0., 0., 3.], vec![2, 2]).unwrap();
    let bias = Tensor::from_f32(vec![1., 1.], vec![2, 1]).unwrap();
    let steps = [
        HostStep::Input,
        HostStep::FullyConnected {
            weights: &weights,
            bias: Some(&bias),
            bias_mode: super::super::dense::BiasMode::Leading,
        },
        HostStep::Relu,
        HostStep::RegressionOutput,
    ];
    let result = execute(
        &steps,
        HostValue::Real(input),
        axes("CBT", &[2, 1, 3]),
        true,
        None,
        "test",
    )
    .unwrap();
    assert_eq!(result.axes.layout().labels(), "CBT");
    assert!(result.next_state.is_empty());
    let HostValue::Real(output) = &result.value else {
        panic!("real output expected")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(output.as_f32_slice().unwrap(), &[3., 0., 7., 0., 11., 0.]);
    let gradient = HostValue::Real(Tensor::from_f32(vec![1.; 6], vec![2, 1, 3]).unwrap());
    let reverse = backward(result.trace.as_ref().unwrap(), gradient, &[]).unwrap();
    let HostValue::Real(dx) = reverse.input_gradient else {
        panic!("real gradient expected")
    };
    assert_eq!(dx.as_f32_slice().unwrap(), &[2., 0., 2., 0., 2., 0.]);
    assert_eq!(reverse.parameter_gradients.len(), 2);
    let (
        index,
        StepGradients::FullyConnected {
            weights: dw,
            bias: Some(db),
        },
    ) = &reverse.parameter_gradients[0]
    else {
        panic!("dense gradient expected")
    };
    assert_eq!(*index, 1);
    assert_eq!(dw.as_f32_slice().unwrap(), &[9., 0., -12., 0.]);
    assert_eq!(db.as_f32_slice().unwrap(), &[3., 0.]);
}

#[test]
fn reverse_uses_forward_parameter_snapshot_after_caller_drops_steps() {
    let input = Tensor::new(vec![1., 2.], vec![2, 1]).unwrap();
    let result = {
        let weights = Tensor::new(vec![2., 0., 0., 3.], vec![2, 2]).unwrap();
        let steps = [
            HostStep::Input,
            HostStep::FullyConnected {
                weights: &weights,
                bias: None,
                bias_mode: super::super::dense::BiasMode::Absent,
            },
        ];
        execute(
            &steps,
            HostValue::Real(input),
            axes("CB", &[2, 1]),
            true,
            None,
            "test",
        )
        .unwrap()
    };
    let _unrelated_weights = Tensor::new(vec![99., 0., 0., 99.], vec![2, 2]).unwrap();
    let gradient = Tensor::new(vec![1., 1.], vec![2, 1]).unwrap();
    let reverse = backward(
        result.trace.as_ref().unwrap(),
        HostValue::Real(gradient.clone()),
        &[],
    )
    .unwrap();
    let second = backward(
        result.trace.as_ref().unwrap(),
        HostValue::Real(gradient),
        &[],
    )
    .unwrap();
    assert!(matches!(
        reverse.parameter_gradients.as_slice(),
        [(1, StepGradients::FullyConnected { bias: None, weights })]
            if weights.as_f64_slice() == Some(&[1., 1., 2., 2.][..])
    ));
    let HostValue::Real(dx) = reverse.input_gradient else {
        panic!("real gradient expected")
    };
    assert_eq!(dx.as_f64_slice().unwrap(), &[2., 3.]);
    let HostValue::Real(second_dx) = second.input_gradient else {
        panic!("real gradient expected")
    };
    assert_eq!(second_dx.as_f64_slice().unwrap(), &[2., 3.]);
}

#[test]
fn identity_only_route_rejects_mismatched_input_axes() {
    let input = Tensor::new(vec![1., 2.], vec![2, 1]).unwrap();
    let wrong = axes("BC", &[1, 2]);
    assert!(execute(
        &[HostStep::Input],
        HostValue::Real(input),
        wrong,
        false,
        None,
        "test"
    )
    .is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn identity_trace_preserves_rank_one_real_and_complex_and_rejects_reshaped_gradients() {
    let input = Tensor::from_f32(vec![1., 2.], vec![2]).unwrap();
    let result = execute(
        &[HostStep::Input],
        HostValue::Real(input),
        axes("C", &[2]),
        true,
        None,
        "test",
    )
    .unwrap();
    let trace = result.trace.as_ref().unwrap();
    let reverse = backward(trace, result.value, &[]).unwrap();
    let HostValue::Real(gradient) = reverse.input_gradient else {
        panic!("real gradient expected")
    };
    assert_eq!(gradient.shape(), &[2]);
    assert_eq!(gradient.as_f32_slice(), Some(&[1., 2.][..]));
    let row = Tensor::from_f32(vec![1., 2.], vec![1, 2]).unwrap();
    assert!(matches!(
        backward(trace, HostValue::Real(row), &[]),
        Err(super::types::HostError::TraceMismatch)
    ));

    let input = runmat_value::ComplexTensor::from_f32(vec![(1., -1.), (2., -2.)], vec![2]).unwrap();
    let result = execute(
        &[HostStep::Input],
        HostValue::Complex(input),
        axes("C", &[2]),
        true,
        None,
        "test",
    )
    .unwrap();
    let trace = result.trace.as_ref().unwrap();
    let reverse = backward(trace, result.value, &[]).unwrap();
    let HostValue::Complex(gradient) = reverse.input_gradient else {
        panic!("complex gradient expected")
    };
    assert_eq!(gradient.shape(), &[2]);
    assert_eq!(gradient.numeric_dtype(), NumericDType::F32);
    assert_eq!(gradient.materialize_f64(), vec![(1., -1.), (2., -2.)]);
    let row =
        runmat_value::ComplexTensor::from_f32(vec![(1., -1.), (2., -2.)], vec![1, 2]).unwrap();
    assert!(matches!(
        backward(trace, HostValue::Complex(row), &[]),
        Err(super::types::HostError::TraceMismatch)
    ));
}

#[test]
fn dropout_complex_adjoint_reuses_the_real_mask_for_both_components() {
    use crate::builtins::common::random;
    use crate::context::RuntimeContext;
    use std::rc::Rc;
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let mut turn = random::try_acquire_turn(Some(&runtime), "test").unwrap();
    random::set_seed_in_turn(&mut turn, 123).unwrap();
    let input = runmat_value::ComplexTensor::from_f32(vec![(1., 4.); 32], vec![4, 2, 4]).unwrap();
    let expected = random::generate_uniform(&mut turn, 32, "test").unwrap();
    random::set_seed_in_turn(&mut turn, 123).unwrap();
    let result = execute(
        &[HostStep::Input, HostStep::Dropout { probability: 0.5 }],
        HostValue::Complex(input),
        axes("CBT", &[4, 2, 4]),
        true,
        Some(&mut turn),
        "test",
    )
    .unwrap();
    let HostValue::Complex(output) = result.value else {
        panic!("complex output")
    };
    assert_eq!(output.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        output.materialize_f64(),
        expected
            .iter()
            .map(|&r| if r < 0.5 { (0., 0.) } else { (2., 8.) })
            .collect::<Vec<_>>()
    );
    let incoming =
        runmat_value::ComplexTensor::from_f32(vec![(3., -2.); 32], vec![4, 2, 4]).unwrap();
    let reverse = backward(
        result.trace.as_ref().unwrap(),
        HostValue::Complex(incoming),
        &[],
    )
    .unwrap();
    let HostValue::Complex(gradient) = reverse.input_gradient else {
        panic!("complex gradient")
    };
    assert_eq!(gradient.numeric_dtype(), NumericDType::F32);
    assert_eq!(
        gradient.materialize_f64(),
        expected
            .iter()
            .map(|&r| if r < 0.5 { (0., 0.) } else { (6., -4.) })
            .collect::<Vec<_>>()
    );
}
