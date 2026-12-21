use std::sync::Arc;

fn unit_bytes(session: &mut crate::RunMatSession, body: &str) -> Arc<[u8]> {
    let source =
        format!("function y = main(x)\ny = helper(x);\nend\nfunction y = helper(x)\n{body}\nend\n");
    futures::executor::block_on(session.compile_executable_unit(
        crate::ExecutableSource::new("fixture", "main.m", &source),
        None,
    ))
    .expect("compiled unit")
    .portable_envelope()
    .expect("envelope")
    .canonical_bytes()
    .expect("canonical bytes")
    .into()
}

#[test]
fn inspection_shares_identical_bytes_but_never_function_identities() {
    let mut session = crate::RunMatSession::with_options(false, false).expect("session");
    let bytes = unit_bytes(&mut session, "y = x + 1;");
    let other = unit_bytes(&mut session, "y = x + 2;");

    let first = runmat_vm::inspect_executable_unit(&bytes).expect("first inspection");
    let copied: Arc<[u8]> = Arc::from(bytes.to_vec());
    let repeated = runmat_vm::inspect_executable_unit(&copied).expect("repeated inspection");
    assert!(std::ptr::eq(first.envelope(), repeated.envelope()));

    let admitted = runmat_vm::admit_executable_unit(&bytes).expect("admission");
    let reissued = runmat_vm::admit_executable_unit(&bytes).expect("second admission");
    for (id, body) in &admitted.registry().functions {
        let again = &reissued.registry().functions[id];
        assert!(!Arc::ptr_eq(
            &body.definition_owner,
            &again.definition_owner
        ));
    }
    assert_eq!(
        first.retained_callable_origin_fingerprints().unwrap(),
        admitted.retained_callable_origin_fingerprints().unwrap()
    );

    let changed = runmat_vm::inspect_executable_unit(&other).expect("other unit");
    assert!(!std::ptr::eq(first.envelope(), changed.envelope()));
    assert_ne!(
        first.retained_callable_origin_fingerprints().unwrap(),
        changed.retained_callable_origin_fingerprints().unwrap()
    );
}

#[test]
fn inspection_rejects_damaged_bytes_after_a_valid_unit() {
    let mut session = crate::RunMatSession::with_options(false, false).expect("session");
    let bytes = unit_bytes(&mut session, "y = x + 1;");
    runmat_vm::inspect_executable_unit(&bytes).expect("valid unit");
    let mut damaged = bytes.to_vec();
    let last = damaged.len() - 1;
    damaged[last] = b' ';
    assert!(runmat_vm::inspect_executable_unit(&Arc::from(damaged)).is_err());
    runmat_vm::inspect_executable_unit(&bytes).expect("valid unit after a rejected one");
}
