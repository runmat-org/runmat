use super::*;

#[test]
fn numeric_unary_preserves_shape() {
    let ctx = ResolveContext::new(Vec::new());
    let out = numeric_unary_type(
        &[Type::Tensor {
            shape: Some(vec![Some(2), Some(3)]),
        }],
        &ctx,
    );
    assert_eq!(
        out,
        Type::Tensor {
            shape: Some(vec![Some(2), Some(3)])
        }
    );
}

#[test]
fn numeric_unary_scalar_tensor_returns_num() {
    let ctx = ResolveContext::new(Vec::new());
    let out = numeric_unary_type(
        &[Type::Tensor {
            shape: Some(vec![Some(1), Some(1)]),
        }],
        &ctx,
    );
    assert_eq!(out, Type::Num);
}

#[test]
fn symbolic_numeric_unary_returns_symbolic() {
    let out = symbolic_numeric_unary_type(&[Type::Symbolic], &ResolveContext::new(Vec::new()));
    assert_eq!(out, Type::Symbolic);
}

#[test]
fn numeric_binary_scalar_returns_num() {
    let out = numeric_binary_type(&[Type::Num, Type::Int], &ResolveContext::new(Vec::new()));
    assert_eq!(out, Type::Num);
}

#[test]
fn numeric_binary_prefers_tensor_shape() {
    let out = numeric_binary_type(
        &[
            Type::Num,
            Type::Tensor {
                shape: Some(vec![Some(4), Some(1)]),
            },
        ],
        &ResolveContext::new(Vec::new()),
    );
    assert_eq!(
        out,
        Type::Tensor {
            shape: Some(vec![Some(4), Some(1)])
        }
    );
}

#[test]
fn numeric_binary_broadcasts_shapes() {
    let out = numeric_binary_type(
        &[
            Type::Tensor {
                shape: Some(vec![Some(1), Some(3)]),
            },
            Type::Tensor {
                shape: Some(vec![Some(2), Some(1)]),
            },
        ],
        &ResolveContext::new(Vec::new()),
    );
    assert_eq!(
        out,
        Type::Tensor {
            shape: Some(vec![Some(2), Some(3)])
        }
    );
}
