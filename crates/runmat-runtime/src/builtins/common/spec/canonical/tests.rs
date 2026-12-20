use super::*;

#[test]
fn fusion_owner_is_the_exact_local_binding_and_retains_duplicate_rejection() {
    crate::builtins::wasm_registry::register_all();
    let binding = crate::builtin::runtime_builtin_bindings_by_name("sin")[0];
    let identity = binding.identity;
    let source = implementation_owner(identity, &[binding]).expect("declaration-owned source");
    assert_eq!(source.binding_variant, Some(identity.variant));
    assert_eq!(source.name, identity.builtin.name);
    assert!(canonical_fusion_declaration(identity).is_some());
    assert!(implementation_owner(identity, &[binding, binding]).is_none());
    let mut detached = binding;
    detached.provenance = None;
    assert!(implementation_owner(identity, &[detached]).is_none());
    detached = binding;
    detached.identity.variant = "foreign";
    assert!(implementation_owner(detached.identity, &[detached]).is_none());
}
