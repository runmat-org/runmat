use super::*;
use futures::executor::block_on;

fn text(s: &str) -> Value {
    Value::CharArray(runmat_value::CharArray::new_row(s))
}

fn matches(switch_value: Value, case: Value) -> bool {
    let result = block_on(switch_case_matches_builtin(None, switch_value, case)).unwrap();
    block_on(crate::condition::logical_truth_from_value(
        result.value(),
        "t",
    ))
    .unwrap_or(false)
}

#[test]
fn char_cases_of_different_lengths_do_not_match_or_error() {
    assert!(!matches(text("abc"), text("x")));
    assert!(!matches(text("zz"), text("zzz")));
    assert!(matches(text("abc"), text("abc")));
}

#[test]
fn cell_cases_match_any_element() {
    let cell = Value::Cell(
        runmat_value::CellArray::new(vec![text("a"), text("zzz"), Value::Num(3.0)], 1, 3).unwrap(),
    );
    assert!(matches(text("zzz"), cell.clone()));
    assert!(!matches(text("zz"), cell.clone()));
    assert!(matches(Value::Num(3.0), cell.clone()));
    assert!(!matches(Value::Num(4.0), cell));
}

#[test]
fn numbers_and_text_never_match() {
    assert!(!matches(Value::Num(97.0), text("a")));
    assert!(matches(Value::Num(2.0), Value::Num(2.0)));
}
