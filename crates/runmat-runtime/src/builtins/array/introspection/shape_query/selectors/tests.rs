use super::*;
use runmat_value::IntegerStorage;

#[test]
fn preserves_wide_integer_selectors_without_binary64() {
    let wide = 9_007_199_254_740_993_u64;
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![1, wide]), vec![1, 2])
        .expect("selector tensor");
    let parsed = parse_dimension_arguments(
        crate::call::FunctionArgumentView::from_slice(&[Value::Tensor(tensor)]),
        EmptySelectorPolicy::Allow,
    )
    .expect("selectors");
    assert_eq!(parsed.values(), &[1, wide]);
}

#[test]
fn vector_in_variadic_scalar_list_is_rejected() {
    let tensor = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("selector tensor");
    assert_eq!(
        parse_dimension_arguments(
            crate::call::FunctionArgumentView::from_slice(&[
                Value::Num(1.0),
                Value::Tensor(tensor)
            ]),
            EmptySelectorPolicy::Allow,
        ),
        Err(DimensionSelectorError::VectorInScalarList)
    );
}
