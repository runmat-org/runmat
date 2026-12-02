//! Indexing into the value of a member: an assignment through an undefined
//! root creates a struct, and a property of a graphics or app handle accepts
//! a following subscript as it does on any other class.

use crate::{execute_text_request_for_testing, RunMatSession};
use runmat_value::Value;

fn run(session: &mut RunMatSession, source: &str) {
    let outcome = execute_text_request_for_testing(session, source).unwrap();
    assert!(outcome.error.is_none(), "{source}: {:?}", outcome.error);
}

fn variable(session: &RunMatSession, name: &str) -> Value {
    session
        .get_variables()
        .unwrap()
        .get(name)
        .cloned()
        .unwrap_or_else(|| panic!("variable {name} is missing"))
}

fn numbers(value: Value) -> Vec<f64> {
    let Value::Tensor(tensor) = value else {
        panic!("expected a numeric array, found {value:?}");
    };
    tensor.as_f64_slice().expect("double storage").to_vec()
}

#[test]
fn assigning_a_function_handle_through_an_undefined_root_creates_a_struct() {
    runmat_gc::gc_test_context(|| {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        run(
            &mut session,
            "clear s; s.f = @(a,b) a+b; r = s.f(2,3); k = isstruct(s); n = numel(fieldnames(s));",
        );
        assert_eq!(variable(&session, "r"), Value::Num(5.0));
        assert_eq!(variable(&session, "k"), Value::Bool(true));
        assert_eq!(variable(&session, "n"), Value::Num(1.0));
        // The same root through a second member reuses the new struct.
        run(
            &mut session,
            "clear t; t.g = @sin; t.h = @(x) x; m = numel(fieldnames(t));",
        );
        assert_eq!(variable(&session, "m"), Value::Num(2.0));
    });
}

#[test]
fn indexing_a_property_value_of_an_app_handle() {
    runmat_gc::gc_test_context(|| {
        let _guard = runmat_runtime::builtins::plotting::lock_plot_test_context();
        runmat_runtime::builtins::plotting::reset_plot_state();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        run(
            &mut session,
            "fig = uifigure('Visible','off'); ax = uiaxes(fig); ax.UserData = [7 8 9]; \
             p = ax.Position; w = ax.Position(3); u = ax.UserData(1); \
             last = ax.UserData(end); sub = ax.Position(1:2);",
        );
        let position = numbers(variable(&session, "p"));
        assert_eq!(variable(&session, "w"), Value::Num(position[2]));
        assert_eq!(variable(&session, "u"), Value::Num(7.0));
        assert_eq!(variable(&session, "last"), Value::Num(9.0));
        assert_eq!(numbers(variable(&session, "sub")), position[..2].to_vec());
        run(
            &mut session,
            "src = ax; src.UserData(2) = 40; v = src.UserData;",
        );
        assert_eq!(numbers(variable(&session, "v")), vec![7.0, 40.0, 9.0]);
        run(&mut session, "delete(fig);");
    });
}
