use super::*;
use runmat_types::*;

#[test]
fn import_from_is_hidden_and_takes_a_path() {
    assert_eq!(
        IMPORT_FROM_DESCRIPTOR.completion_policy,
        BuiltinCompletionPolicy::HiddenInternal
    );
    let call = CallRequest {
        literals: LiteralContext::new(Vec::new()),
        arguments: Vec::new(),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
    };
    assert!(!inference::infer(&call, &IMPORT_FROM_CATALOG_ENTRY)
        .diagnostics
        .is_empty());
}
