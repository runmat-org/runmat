use super::*;
use crate::object::indexing::ObjectIndexComponent;
use runmat_value::Value;

fn index(values: &[f64]) -> ObjectSubscript {
    ObjectSubscript::parentheses(ObjectIndexSelector::IndexValues {
        components: runmat_value::ExactArrayStorage::shared_unbounded(
            values
                .iter()
                .map(|value| ObjectIndexComponent::Value(Value::Num(*value)))
                .collect::<Vec<_>>(),
        ),
    })
}

#[test]
fn fixed_assignment_rejects_linear_growth_while_ordinary_assignment_preserves_it() {
    let step = index(&[3.0]);
    assert!(futures::executor::block_on(plan_for_fixed_assignment(&[1, 2], &step)).is_err());
    let grown = futures::executor::block_on(plan_for_shape(&[1, 2], &step, true)).unwrap();
    assert_eq!(grown.indices, vec![2]);
}

#[test]
fn fixed_assignment_rejects_dimension_growth_even_when_linear_offset_fits() {
    let step = index(&[3.0, 1.0]);
    assert!(futures::executor::block_on(plan_for_fixed_assignment(&[2, 2], &step)).is_err());
}

#[test]
fn fixed_assignment_preserves_valid_column_major_selection() {
    let step = index(&[2.0, 3.0]);
    let planned = futures::executor::block_on(plan_for_fixed_assignment(&[2, 3], &step)).unwrap();
    assert_eq!(planned.indices, vec![5]);
    assert_eq!(planned.output_shape, vec![1, 1]);

    let ObjectIndexSelector::IndexValues { components } = step.selector() else {
        unreachable!("ordinary test indices")
    };
    use crate::builtins::common::shape::ValueDimensions;
    for shape in [
        ValueDimensions::Stored(&[2, 3]),
        ValueDimensions::Inline([2, 3]),
    ] {
        let read = futures::executor::block_on(plan_for_components_with_context(
            None, shape, components, false,
        ))
        .unwrap();
        assert_eq!(read.indices, planned.indices);
        assert_eq!(read.output_shape, planned.output_shape);
    }
}
