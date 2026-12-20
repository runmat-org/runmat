use super::*;
use runmat_value::HandleRef;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn nested_inputs_keep_managed_handles_alive_until_preparation_ends() {
    runmat_gc::gc_test_context(|| {
        let initial = runmat_gc::gc_allocate_rooted(Value::String("managed".into())).unwrap();
        let handle = initial.handle();
        let input = Value::HandleObject(HandleRef {
            class_name: "PreferenceInput".into(),
            target: handle,
            valid: true,
        });
        let roots = PreferenceInputRoots::for_values(&[input]).unwrap();
        initial.unroot().unwrap();
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_clone_value(&handle).is_ok());
        drop(roots);
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
    });
}
