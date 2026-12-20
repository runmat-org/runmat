#[path = "support/mod.rs"]
mod test_helpers;

use runmat_value::Value;
use runmat_vm::Bytecode;
use test_helpers::{compile_source, interpret};

fn run_scalars(source: &str, names: &[&str]) -> Vec<f64> {
    let bytecode: Bytecode = compile_source(source).expect("source compiles");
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
fn complex_scalar_indexing_reads_assigns_and_deletes() {
    let source = r#"z = 1 + 2i; a = z(1); b = z(:); c = z(end); d = z(1,1);
s = real(a) + 10*imag(b) + 100*real(c) + 1000*imag(d);
z(2) = 3; n = numel(z); w = real(z(2)) + imag(z(1));
y = 1 + 2i; y(1) = []; m = numel(y);"#;
    let got = run_scalars(source, &["s", "n", "w", "m"]);
    assert_eq!(got, vec![1.0 + 20.0 + 100.0 + 2000.0, 2.0, 5.0, 0.0]);
}

#[test]
fn logical_array_scalar_index_assignment_and_deletion() {
    let source = r#"k = false(3,1); k(2) = true; a = double(sum(k)); b = double(k(2));
c = double(islogical(k)); m = true(1,3); m(2) = []; n = numel(m);"#;
    let got = run_scalars(source, &["a", "b", "c", "n"]);
    assert_eq!(got, vec![1.0, 1.0, 1.0, 2.0]);
}

#[test]
fn logical_scalar_index_assignment_stays_logical() {
    let source = r#"k = false(1,1); q = 2; k(q) = true; c = double(islogical(k)); n = numel(k);
j = true; j(3) = false; d = double(islogical(j)); m = numel(j);"#;
    let got = run_scalars(source, &["c", "n", "d", "m"]);
    assert_eq!(got, vec![1.0, 2.0, 1.0, 3.0]);
}

#[test]
fn brace_assignment_with_two_subscripts_through_a_field() {
    let source = r#"s.c = cell(2); s.c{1,2} = 140; s.c{2,1} = 7; v = s.c{1,2} + s.c{2};
n = numel(s.c);"#;
    let got = run_scalars(source, &["v", "n"]);
    assert_eq!(got, vec![147.0, 4.0]);
}

#[test]
fn indexed_cell_assignment_creates_a_cell_variable() {
    let source = r#"opL(1:2,1:3) = {'E'}; n = numel(opL); c = double(iscell(opL));
e = double(strcmp(opL{2,3}, 'E'));"#;
    let got = run_scalars(source, &["n", "c", "e"]);
    assert_eq!(got, vec![6.0, 1.0, 1.0]);
}
