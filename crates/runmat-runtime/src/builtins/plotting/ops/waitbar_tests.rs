use super::*;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run};
use runmat_value::{CellArray, StringArray, Tensor};

fn waitbar_builtin(args: Vec<Value>) -> BuiltinResult<f64> {
    super::waitbar_builtin(crate::call::BuiltinArguments::from_borrowed(&args, None)?)
}

fn setup() -> crate::builtins::plotting::state::PlotTestLockGuard {
    let guard = lock_plot_registry();
    ensure_plot_test_env();
    reset_hold_state_for_run();
    let _ = clear_figure(None);
    guard
}

#[test]
fn waitbar_creates_and_updates_progress_figure() {
    let _guard = setup();
    let handle = waitbar_builtin(vec![
        Value::Num(0.25),
        Value::String("Loading".into()),
        Value::String("Name".into()),
        Value::String("Progress".into()),
    ])
    .unwrap();

    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Name".into())]).unwrap(),
        Value::String("Progress".into())
    );
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("WaitbarMessage".into())
        ])
        .unwrap(),
        Value::String("Loading".into())
    );

    let nonscalar =
        Value::Tensor(Tensor::new(vec![0.5, 0.75], vec![1, 2]).expect("two progress values"));
    for invalid_args in [vec![nonscalar.clone()], vec![Value::Num(0.5), nonscalar]] {
        let error = waitbar_builtin(invalid_args).expect_err("non-scalar control");
        assert_eq!(error.identifier(), Some("RunMat:waitbar:InvalidArgument"));
    }
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("WaitbarProgress".into())
        ])
        .unwrap(),
        Value::Num(0.25)
    );

    let same = waitbar_builtin(vec![
        Value::Num(0.75),
        Value::Num(handle),
        Value::String("Almost done".into()),
    ])
    .unwrap();
    assert_eq!(same, handle);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("WaitbarProgress".into())
        ])
        .unwrap(),
        Value::Num(0.75)
    );
}

#[test]
fn waitbar_progress_without_handle_updates_existing_waitbar() {
    let _guard = setup();
    let before = super::super::state::figure_handles().len();
    let handle = waitbar_builtin(vec![Value::Num(0.25), Value::String("Loading".into())])
        .expect("create waitbar");
    let after_create = super::super::state::figure_handles().len();
    let same = waitbar_builtin(vec![Value::Num(0.75)]).expect("update waitbar");
    assert_eq!(same, handle);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("WaitbarProgress".into())
        ])
        .unwrap(),
        Value::Num(0.75)
    );
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("WaitbarMessage".into())
        ])
        .unwrap(),
        Value::String("Loading".into())
    );
    assert_eq!(after_create, before + 1);
    assert_eq!(super::super::state::figure_handles().len(), after_create);
}

#[test]
fn waitbar_accepts_array_messages_and_compatibility_properties() {
    let _guard = setup();
    let message = StringArray::new(vec!["Preparing".into(), "Solving".into()], vec![2, 1])
        .expect("string array");
    let handle = waitbar_builtin(vec![
        Value::Num(0.1),
        Value::StringArray(message),
        Value::String("Units".into()),
        Value::String("normalized".into()),
        Value::String("WindowStyle".into()),
        Value::String("modal".into()),
    ])
    .expect("waitbar with string-array message");
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("WaitbarMessage".into())
        ])
        .unwrap(),
        Value::String("Preparing\nSolving".into())
    );

    let cell = CellArray::new(
        vec![
            Value::String("Phase 1".into()),
            Value::String("Phase 2".into()),
        ],
        1,
        2,
    )
    .expect("cell message");
    let same = waitbar_builtin(vec![Value::Num(0.2), Value::Num(handle), Value::Cell(cell)])
        .expect("waitbar with cell message");
    assert_eq!(same, handle);
    assert_eq!(
        get_builtin(vec![
            Value::Num(handle),
            Value::String("WaitbarMessage".into())
        ])
        .unwrap(),
        Value::String("Phase 1\nPhase 2".into())
    );
}

#[test]
fn waitbar_accepts_tag_property_and_uses_default_tag() {
    let _guard = setup();
    let handle = waitbar_builtin(vec![Value::Num(0.1)]).expect("default waitbar");
    assert_eq!(
        get_builtin(vec![Value::Num(handle), Value::String("Tag".into())]).unwrap(),
        Value::String("TMWWaitbar".into())
    );

    let tagged = waitbar_builtin(vec![
        Value::Num(0.2),
        Value::String("Tagged".into()),
        Value::String("Tag".into()),
        Value::String("client-progress".into()),
    ])
    .expect("tagged waitbar");
    assert_eq!(
        get_builtin(vec![Value::Num(tagged), Value::String("Tag".into())]).unwrap(),
        Value::String("client-progress".into())
    );
}

#[test]
fn waitbar_integer_roles_are_independently_gated() {
    let _guard = setup();
    let progress = Value::Int(IntValue::U8(1));
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = waitbar_builtin(vec![progress.clone()]).expect_err("progress gate");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:WaitbarIntegerProgressExtension")
        );
    }
    let handle = {
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        waitbar_builtin(vec![progress, Value::from("Loading")]).expect("integer progress")
    };
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = waitbar_builtin(vec![
            Value::Num(0.5),
            Value::Int(IntValue::U32(handle as u32)),
        ])
        .expect_err("handle gate");
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:WaitbarIntegerHandleExtension")
        );
    }
}
