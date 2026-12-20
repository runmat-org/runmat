#[path = "support/mod.rs"]
mod test_helpers;

use runmat_value::Value;
use test_helpers::{compile_source, interpret};

fn run_scalars(source: &str, names: &[&str]) -> Vec<f64> {
    let bytecode = compile_source(source).expect("source compiles");
    let vars = interpret(&bytecode).expect("source executes");
    names
        .iter()
        .map(|name| {
            let slot = bytecode
                .var_names
                .iter()
                .find_map(|(&slot, n)| (n == name).then_some(slot))
                .unwrap_or_else(|| panic!("named {name} slot"));
            match vars.get(slot) {
                Some(Value::Num(v)) => *v,
                other => panic!("{name} must be a real double scalar, got {other:?}"),
            }
        })
        .collect()
}

#[test]
fn matrix_literal_drops_empty_rows_of_any_size() {
    let source = r#"s = 1; a = [s(2:end) - 1; 7]; n = numel(a); v = a(1);
b = [zeros(1, 0); 2; 3]; m = numel(b);"#;
    let got = run_scalars(source, &["n", "v", "m"]);
    assert_eq!(got, vec![1.0, 7.0, 2.0]);
}

#[test]
fn cell_concatenation_drops_empty_non_cell_operands() {
    let source = r#"a = vertcat([], {1, 2, 3}); n = numel(a); r = size(a, 1);
b = horzcat([], {1, 2}); m = numel(b); c = [[]; {1, 2, 3}]; k = numel(c);
d = [{}, [], {}]; e = numel(d);"#;
    let got = run_scalars(source, &["n", "r", "m", "k", "e"]);
    assert_eq!(got, vec![3.0, 1.0, 2.0, 3.0, 0.0]);
}

#[test]
fn table_row_deletion_and_vertical_concatenation() {
    let source = r#"T = table([1; 2; 3], [10; 20; 30], 'VariableNames', {'x', 'y'});
T([1 3], :) = []; a = height(T); b = T.y(1);
U = [T; T]; c = height(U); d = sum(U.x); W = [[]; T]; e = height(W);"#;
    let got = run_scalars(source, &["a", "b", "c", "d", "e"]);
    assert_eq!(got, vec![1.0, 20.0, 2.0, 4.0, 1.0]);
}
