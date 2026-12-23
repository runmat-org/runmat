#[test]
fn dynamic_workspace_requires_explicit_execution_context() {
    use runmat_builtins::DynamicWorkspaceBuiltin;

    for builtin in [
        DynamicWorkspaceBuiltin::Eval,
        DynamicWorkspaceBuiltin::Evalc,
        DynamicWorkspaceBuiltin::Evalin,
        DynamicWorkspaceBuiltin::Assignin,
    ] {
        let err = futures::executor::block_on(
            crate::context::execute_selected_dynamic_workspace_retained(
                None,
                builtin,
                crate::builtins::common::test_support::builtin_arguments(Vec::new()),
                None,
            ),
        )
        .expect_err("dynamic workspace execution requires an explicit context");
        assert_eq!(err.identifier(), Some("RunMat:DynamicWorkspaceRequiresVm"));
    }
}
