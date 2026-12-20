use super::*;
use runmat_value::{CellArray, Tensor};

#[test]
fn typed_parser_preserves_union_and_owner() {
    let query = parse_request(
        crate::call::FunctionArgumentView::from_slice(&[
            Value::from("a*"),
            Value::from("-regexp"),
            Value::from("^b"),
        ]),
        WorkspaceQueryOwner::Who,
    )
    .expect("query");
    assert!(query.matches("alpha"));
    assert!(query.matches("beta"));
    assert!(!query.matches("gamma"));
    let invalid = parse_request(
        crate::call::FunctionArgumentView::from_slice(&[Value::from("-regexp")]),
        WorkspaceQueryOwner::Whos,
    )
    .expect_err("missing regex");
    assert_eq!(invalid.context.builtin.as_deref(), Some("whos"));
}

#[test]
fn canonical_descriptor_roles_match_both_query_owners() {
    for owner in [WorkspaceQueryOwner::Who, WorkspaceQueryOwner::Whos] {
        assert!(owner.descriptor().errors.len() >= 10);
        assert!(owner
            .error(QueryError::FileRequiresFilename)
            .code
            .ends_with("FILE_REQUIRES_FILENAME"));
        assert!(owner
            .error(QueryError::SelectorType)
            .code
            .ends_with("SELECTOR_ARG_TYPE"));
        assert!(owner
            .error(QueryError::WildcardInvalid)
            .code
            .ends_with("PATTERN_INVALID"));
    }
}

#[test]
fn numeric_and_nested_numeric_selectors_reject_without_provider_access() {
    let numeric = Value::Tensor(Tensor::new(vec![1.0], vec![1, 1]).expect("tensor"));
    assert!(parse_request(
        crate::call::FunctionArgumentView::from_slice(std::slice::from_ref(&numeric)),
        WorkspaceQueryOwner::Who
    )
    .is_err());
    let cell = CellArray::new(vec![numeric], 1, 1).expect("cell");
    assert!(parse_request(
        crate::call::FunctionArgumentView::from_slice(&[Value::Cell(cell)]),
        WorkspaceQueryOwner::Whos
    )
    .is_err());
}
