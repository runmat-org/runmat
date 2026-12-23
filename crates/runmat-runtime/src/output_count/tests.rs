use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn requested_prefix_bounds_are_explicit_and_descriptor_derived() {
    for (descriptor, maximum, error) in [
        (
            &runmat_builtins::LINPROG_DESCRIPTOR,
            5,
            &runmat_builtins::LINPROG_ERROR_INVALID_ARGUMENT,
        ),
        (
            &runmat_builtins::CONEPROG_DESCRIPTOR,
            5,
            &runmat_builtins::CONEPROG_ERROR_INVALID_ARGUMENT,
        ),
    ] {
        for requested in 0..=maximum {
            let _outputs = push_output_count(Some(requested)).expect("output-count scope");
            validate_bounded_outputs(descriptor, error, "solver").expect("valid prefix");
        }
        let _outputs = push_output_count(Some(maximum + 1)).expect("output-count scope");
        let rejected = validate_bounded_outputs(descriptor, error, "solver").unwrap_err();
        assert_eq!(rejected.gpu_gather_retry, crate::GpuGatherRetry::Never);
        // ByRequestedOutputCount owners are not globally reinterpreted.
        validate_fixed_outputs(descriptor, error, "solver").expect("fixed-only wrapper unchanged");
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn nested_implicit_scope_does_not_inherit_outer_requested_count() {
    assert_eq!(current_output_scope(), InvocationOutputScope::Unscoped);
    let outer = push_output_count(Some(0)).expect("output-count scope");
    assert_eq!(current_output_scope(), InvocationOutputScope::Requested(0));
    {
        let _inner = push_output_count(None).expect("output-count scope");
        assert_eq!(current_output_scope(), InvocationOutputScope::Implicit);
        assert_eq!(current_output_count(), None);
    }
    assert_eq!(current_output_scope(), InvocationOutputScope::Requested(0));
    drop(outer);
    assert_eq!(current_output_scope(), InvocationOutputScope::Unscoped);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn direct_guards_remove_their_exact_out_of_order_overlay() {
    let first = push_output_count(Some(1)).expect("output-count scope");
    let second = push_output_count(Some(2)).expect("output-count scope");
    assert_eq!(current_output_scope(), InvocationOutputScope::Requested(2));

    drop(first);
    assert_eq!(current_output_scope(), InvocationOutputScope::Requested(2));
    drop(second);
    assert_eq!(current_output_scope(), InvocationOutputScope::Unscoped);
}

#[test]
fn selected_builtin_output_projection_excludes_sibling_poll_scopes() {
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let selected = futures::executor::block_on(runtime.scope(async {
        let _outer = push_output_count(Some(4)).unwrap();
        let selected = runtime.clone().with_selected_builtin_output_projection();
        assert_eq!(current_output_count_in(Some(&selected)), Some(4));
        runtime
            .scope(async {
                let _inner = push_output_count(Some(1)).unwrap();
                assert_eq!(current_output_count(), Some(1));
                assert_eq!(current_output_count_in(Some(&selected)), Some(4));
            })
            .await;
        assert_eq!(current_output_count_in(Some(&selected)), Some(4));
        selected
    }));
    assert_eq!(current_output_count_in(Some(&selected)), None);
    assert_eq!(current_output_count_in(Some(&runtime)), None);
}

#[test]
fn selected_output_projection_never_inherits_a_foreign_ambient_request() {
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let foreign = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let _selected = runtime.enter();
    for count in [None, Some(0), Some(7), Some(8)] {
        let _count = push_output_count(count).unwrap();
        let _foreign = foreign.enter();
        let _foreign_count = push_output_count(Some(1)).unwrap();
        assert_eq!(current_output_count_in(Some(&runtime)), count);
        assert_eq!(current_output_count_in(None), Some(1));
        let checked = validate_bounded_outputs_in(
            &runmat_builtins::FMINCON_DESCRIPTOR,
            &runmat_builtins::FMINCON_ERROR_INVALID_ARGUMENT,
            "fmincon",
            Some(&runtime),
        );
        assert_eq!(checked.is_ok(), count.is_none_or(|count| count <= 7));
    }
    // Unscoped selected authority likewise must not consult the foreign one.
    let _foreign = foreign.enter();
    let _foreign_count = push_output_count(Some(6)).unwrap();
    assert_eq!(current_output_count_in(Some(&runtime)), None);
    assert_eq!(current_output_count_in(None), Some(6));
}
