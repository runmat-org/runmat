use super::*;
use runmat_builtins::GROOT_DESCRIPTOR;

#[test]
fn groot_descriptor_signature_present() {
    assert_eq!(GROOT_DESCRIPTOR.signatures.len(), 1);
    assert_eq!(GROOT_DESCRIPTOR.signatures[0].label, "root = groot()");
}

#[test]
fn groot_returns_root_handle_zero() {
    assert_eq!(groot_builtin().unwrap(), 0.0);
}
