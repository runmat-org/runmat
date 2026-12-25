use super::*;
use runmat_builtins::LiteralValue;

#[test]
fn transpose_swaps_first_two_dims() {
    let ty = Type::Tensor {
        shape: Some(vec![Some(2), Some(3), Some(4)]),
    };
    let out = transpose_type(&[ty], &ResolveContext::new(Vec::new()));
    assert_eq!(
        out,
        Type::Tensor {
            shape: Some(vec![Some(3), Some(2), Some(4)])
        }
    );
}

#[test]
fn dot_type_uses_literal_dim_for_vector() {
    let vec_type = Type::Tensor {
        shape: Some(vec![Some(3), Some(1)]),
    };
    let ctx = ResolveContext::new(vec![
        LiteralValue::Unknown,
        LiteralValue::Unknown,
        LiteralValue::Number(1.0),
    ]);
    let out = dot_type(&[vec_type.clone(), vec_type, Type::Num], &ctx);
    assert_eq!(out, Type::Num);
}

#[test]
fn cross_type_preserves_shape_when_dimension_has_length_three() {
    let lhs = Type::Tensor {
        shape: Some(vec![Some(2), Some(3)]),
    };
    let rhs = Type::Tensor {
        shape: Some(vec![Some(2), Some(3)]),
    };
    let ctx = ResolveContext::new(vec![
        LiteralValue::Unknown,
        LiteralValue::Unknown,
        LiteralValue::Number(2.0),
    ]);
    let out = cross_type(&[lhs, rhs, Type::Num], &ctx);
    assert_eq!(
        out,
        Type::Tensor {
            shape: Some(vec![Some(2), Some(3)])
        }
    );
}
