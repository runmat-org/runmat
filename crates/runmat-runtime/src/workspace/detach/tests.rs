use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn detached_root_projects_its_original_values_and_retires_with_owner() {
    runmat_gc::gc_test_context(|| {
        let allocation = runmat_gc::gc_allocate_rooted(Value::Num(73.0)).unwrap();
        let handle = allocation.handle();
        let detached = DetachedWorkspaceValues::new(vec![(
            "retained".into(),
            Value::HandleObject(runmat_value::HandleRef {
                class_name: "DetachedRootFixture".into(),
                target: handle,
                valid: true,
            }),
        )])
        .unwrap();
        allocation.unroot().unwrap();
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_clone_value(&handle).is_ok());

        let expected = &detached.entries()[0].1;
        let mut found_original = false;
        runmat_gc::gc_visit_retained_values(&[], &mut |value| {
            found_original |= std::ptr::eq(value, expected);
            Some(())
        })
        .expect("detached values have a complete retained-root projection");
        assert!(
            found_original,
            "root projection must not visit a Value copy"
        );
        drop(detached);
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
    });
}
