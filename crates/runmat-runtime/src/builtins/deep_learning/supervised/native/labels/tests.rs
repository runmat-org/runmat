use super::*;
use runmat_builtins::DeepLearningAxisLayout;
use runmat_value::{IntegerStorage, NumericDType, StringArray};

#[test]
fn wide_integer_ids_remain_distinct_and_follow_physical_channel_axis() {
    let first = (1_u64 << 53) + 1;
    let labels = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![first, first + 1]), vec![2, 1]).unwrap(),
    );
    let axes = AxisPlan::new(DeepLearningAxisLayout::parse("CB", 2).unwrap(), &[2, 2]).unwrap();
    let plan = LabelTargetPlan::admit(&labels, &axes, "test").unwrap();
    let Value::StringArray(classes) = plan.classes_value().unwrap() else {
        panic!("class labels expected")
    };
    assert_eq!(
        classes.data(),
        vec![first.to_string(), (first + 1).to_string()]
    );
    let one_hot = plan.one_hot(NumericDType::F32).unwrap();
    assert_eq!(one_hot.as_f32_slice(), Some(&[1., 0., 0., 1.][..]));

    let text = Value::StringArray(
        StringArray::new(vec!["right".into(), "left".into()], vec![2, 1]).unwrap(),
    );
    let axes = AxisPlan::new(DeepLearningAxisLayout::parse("BC", 2).unwrap(), &[2, 2]).unwrap();
    let plan = LabelTargetPlan::admit(&text, &axes, "test").unwrap();
    assert_eq!(
        plan.one_hot(NumericDType::F64).unwrap().as_f64_slice(),
        Some(&[0., 1., 1., 0.][..])
    );
}

#[test]
fn label_count_and_non_singleton_time_reject_before_allocation() {
    let labels =
        Value::StringArray(StringArray::new(vec!["a".into(), "b".into()], vec![2, 1]).unwrap());
    let axes = AxisPlan::new(DeepLearningAxisLayout::parse("CBT", 3).unwrap(), &[2, 2, 3]).unwrap();
    assert!(LabelTargetPlan::admit(&labels, &axes, "test").is_err());
    let axes = AxisPlan::new(DeepLearningAxisLayout::parse("CB", 2).unwrap(), &[2, 3]).unwrap();
    assert!(LabelTargetPlan::admit(&labels, &axes, "test").is_err());
}
