use super::*;
use runmat_builtins::DeepLearningAxisLayout;
use runmat_value::{ObjectInstance, StringArray};

fn axes(format: &str, shape: &[usize]) -> AxisPlan {
    AxisPlan::new(
        DeepLearningAxisLayout::parse(format, shape.len()).unwrap(),
        shape,
    )
    .unwrap()
}

#[test]
fn classification_labels_and_numeric_probabilities_have_distinct_admission() {
    let output = axes("CB", &[2, 3]);
    let labels = Value::StringArray(
        StringArray::new(vec!["b".into(), "a".into(), "b".into()], vec![3, 1]).unwrap(),
    );
    let admitted = TrainingTarget::admit(
        TrainingCaller::Trainnet,
        Some(LossKind::Classification),
        &[],
        &labels,
        &output,
    )
    .unwrap();
    assert!(matches!(admitted, TrainingTarget::Labels(_)));
    assert_eq!(admitted.loss(), LossKind::Classification);

    let numeric =
        Value::Tensor(Tensor::from_f32(vec![0.2, 0.8, 0.3, 0.7, 0.4, 0.6], vec![3, 2]).unwrap());
    let admitted = TrainingTarget::admit(
        TrainingCaller::Trainnet,
        Some(LossKind::Classification),
        &[],
        &numeric,
        &output,
    )
    .unwrap();
    assert!(matches!(admitted, TrainingTarget::Numeric { .. }));
}

#[test]
fn terminal_output_identity_sets_loss_without_string_class_comparison() {
    let output = axes("CB", &[2, 2]);
    let target = Value::Tensor(Tensor::new(vec![0., 1., 1., 0.], vec![2, 2]).unwrap());
    let layers = vec![Value::Object(ObjectInstance::new(
        runmat_builtins::CLASSIFICATION_OUTPUT_LAYER_CLASS.owned(),
    ))];
    assert_eq!(
        TrainingTarget::admit(
            TrainingCaller::TrainNetwork,
            None,
            &layers,
            &target,
            &output,
        )
        .unwrap()
        .loss(),
        LossKind::Classification
    );
}
