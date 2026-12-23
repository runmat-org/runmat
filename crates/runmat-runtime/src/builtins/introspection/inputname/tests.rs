use super::*;
use runmat_types::{SourceId, Span};
use runmat_value::{IntegerStorage, Tensor};

fn span_of(source: &str, needle: &str) -> Span {
    let start = source.find(needle).expect("needle present");
    Span {
        start,
        end: start + needle.len(),
    }
}

#[test]
fn inputname_reads_simple_caller_argument_name() {
    let source = "out = probe(alpha, alpha + 1, 7);";
    let _catalog_guard = crate::source_context::replace_source_catalog(vec![(
        SourceId(7),
        "/tmp/caller.m".to_string(),
        source.to_string(),
    )])
    .expect("inputname source catalog admission");
    let _callsite_guard = crate::callsite::push_function_input_callsite(
        Some(SourceId(7)),
        Some(vec![
            span_of(source, "alpha"),
            span_of(source, "alpha + 1"),
            span_of(source, "7"),
        ]),
    )
    .expect("inputname callsite");

    let name = dispatch_inputname(vec![Value::Num(1.0)]).expect("inputname succeeds");
    assert_eq!(name, Value::CharArray(CharArray::new_row("alpha")));
}

#[test]
fn selected_function_arity_bounds_inputname_before_callsite_text() {
    let source = "out = probe(alpha, beta);";
    let _catalog_guard = crate::source_context::replace_source_catalog(vec![(
        SourceId(71),
        "/tmp/selected_caller.m".to_string(),
        source.to_string(),
    )])
    .expect("inputname source catalog admission");
    let _callsite_guard = crate::callsite::push_function_input_callsite(
        Some(SourceId(71)),
        Some(vec![span_of(source, "alpha"), span_of(source, "beta")]),
    )
    .expect("inputname callsite");
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_invocation_arity(crate::context::RuntimeInvocationArity::function(1, 1));
    let error = dispatch_inputname_in_context(Some(&runtime), vec![Value::Num(2.0)])
        .expect_err("selected function supplied only one argument");
    assert_eq!(
        error.identifier(),
        INPUTNAME_ERROR_ARGUMENT_EXCEEDS_INPUTS.identifier
    );
}

#[test]
fn inputname_returns_empty_for_expression_literal_and_missing_context() {
    let source = "out = probe(alpha, alpha + 1, 7);";
    let _catalog_guard = crate::source_context::replace_source_catalog(vec![(
        SourceId(8),
        "/tmp/caller.m".to_string(),
        source.to_string(),
    )])
    .expect("inputname source catalog admission");
    let _callsite_guard = crate::callsite::push_function_input_callsite(
        Some(SourceId(8)),
        Some(vec![
            span_of(source, "alpha"),
            span_of(source, "alpha + 1"),
            span_of(source, "7"),
        ]),
    )
    .expect("inputname callsite");

    let expr = dispatch_inputname(vec![Value::Num(2.0)]).expect("inputname succeeds");
    let literal = dispatch_inputname(vec![Value::Num(3.0)]).expect("inputname succeeds");
    let empty = Value::CharArray(CharArray::from_code_units(Vec::new(), 0, 0).unwrap());
    assert_eq!(expr, empty);
    assert_eq!(literal, empty);
    let missing = dispatch_inputname(vec![Value::Num(4.0)]).unwrap_err();
    assert_eq!(
        missing.identifier(),
        INPUTNAME_ERROR_ARGUMENT_EXCEEDS_INPUTS.identifier
    );
}

#[test]
fn inputname_reads_typed_integer_tensor_index_exactly() {
    let source = "out = probe(alpha, beta);";
    let _catalog_guard = crate::source_context::replace_source_catalog(vec![(
        SourceId(9),
        "/tmp/caller.m".to_string(),
        source.to_string(),
    )])
    .expect("inputname source catalog admission");
    let _callsite_guard = crate::callsite::push_function_input_callsite(
        Some(SourceId(9)),
        Some(vec![span_of(source, "alpha"), span_of(source, "beta")]),
    )
    .expect("inputname callsite");
    let tensor =
        Tensor::new_integer(IntegerStorage::U64(vec![2]), vec![1, 1]).expect("integer tensor");

    let name = dispatch_inputname(vec![Value::Tensor(tensor)]).expect("inputname succeeds");
    assert_eq!(name, Value::CharArray(CharArray::new_row("beta")));
}

#[test]
fn inputname_propagates_dot_and_cell_indexing_to_later_arguments_only() {
    let empty = Value::CharArray(CharArray::from_code_units(Vec::new(), 0, 0).unwrap());
    for (source_id, source, indexed) in [
        (
            SourceId(11),
            "out = probe(alpha, object.field, beta);",
            "object.field",
        ),
        (
            SourceId(12),
            "out = probe(alpha, cells{2}, beta);",
            "cells{2}",
        ),
    ] {
        let _catalog_guard = crate::source_context::replace_source_catalog(vec![(
            source_id,
            "/tmp/caller.m".to_string(),
            source.to_string(),
        )])
        .expect("inputname source catalog admission");
        let _callsite_guard = crate::callsite::push_function_input_callsite(
            Some(source_id),
            Some(vec![
                span_of(source, "alpha"),
                span_of(source, indexed),
                span_of(source, "beta"),
            ]),
        )
        .expect("inputname callsite");
        assert_eq!(
            dispatch_inputname(vec![Value::Num(1.0)]).unwrap(),
            Value::CharArray(CharArray::new_row("alpha"))
        );
        assert_eq!(dispatch_inputname(vec![Value::Num(2.0)]).unwrap(), empty);
        assert_eq!(dispatch_inputname(vec![Value::Num(3.0)]).unwrap(), empty);
    }
}

#[test]
fn inputname_does_not_treat_decimal_or_string_dots_as_comma_lists() {
    assert!(!contains_comma_list_indexing("1.25"));
    assert!(!contains_comma_list_indexing("'example.name'"));
    assert!(!contains_comma_list_indexing("alpha + 1"));
    assert!(!contains_comma_list_indexing("pkg.func(alpha)"));
    assert!(contains_comma_list_indexing("object.field"));
    assert!(contains_comma_list_indexing("cells { 2 }"));
}

#[test]
fn inputname_rejects_unrepresentable_double_index_before_cast() {
    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };

    assert_eq!(numeric_index(&Value::Num(boundary)), None);
}

#[test]
fn inputname_accepts_all_integer_scalar_classes_and_rejects_logical() {
    let source = "out = probe(alpha);";
    let _catalog_guard = crate::source_context::replace_source_catalog(vec![(
        SourceId(10),
        "/tmp/caller.m".to_string(),
        source.to_string(),
    )])
    .expect("inputname source catalog admission");
    let _callsite_guard = crate::callsite::push_function_input_callsite(
        Some(SourceId(10)),
        Some(vec![span_of(source, "alpha")]),
    )
    .expect("inputname callsite");
    for index in [
        runmat_value::IntValue::I8(1),
        runmat_value::IntValue::I16(1),
        runmat_value::IntValue::I32(1),
        runmat_value::IntValue::I64(1),
        runmat_value::IntValue::U8(1),
        runmat_value::IntValue::U16(1),
        runmat_value::IntValue::U32(1),
        runmat_value::IntValue::U64(1),
    ] {
        assert_eq!(
            dispatch_inputname(vec![Value::Int(index)]).unwrap(),
            Value::CharArray(CharArray::new_row("alpha"))
        );
    }
    assert!(dispatch_inputname(vec![Value::Bool(true)]).is_err());
    assert!(dispatch_inputname(vec![Value::LogicalArray(
        runmat_value::LogicalArray::new(vec![1], vec![1, 1]).unwrap()
    )])
    .is_err());
}

#[test]
fn inputname_rejects_resident_index_without_provider_access() {
    let resident = Value::GpuTensor(
        runmat_accelerate_api::test_support::TestAllocationOwner::new()
            .allocate_zeroed(
                vec![1, 1],
                runmat_accelerate_api::NumericElementType::F64,
                runmat_accelerate_api::GpuTensorStorage::Real,
            )
            .expect("valid unregistered resident fixture")
            .handle,
    );
    let error = dispatch_inputname(vec![resident]).unwrap_err();
    assert_eq!(
        error.identifier(),
        INPUTNAME_ERROR_ARGUMENT_INVALID.identifier
    );
}
