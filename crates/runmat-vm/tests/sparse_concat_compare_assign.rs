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
                Some(Value::Tensor(t)) if t.materialize_f64().len() == 1 => t.materialize_f64()[0],
                other => panic!("{name} must be a real double scalar, got {other:?}"),
            }
        })
        .collect()
}

#[test]
fn sparse_vertical_and_horizontal_concatenation_stay_sparse() {
    let source = r#"R = sparse([1 2 3], [2 3 1], [1 2 3], 3, 3); V = [R; R];
a = double(issparse(V)); b = size(V, 1); c = full(V(5,3)); H = [R R 2*R]; d = size(H, 2);
e = double(issparse(H)); f = nnz(H);"#;
    let got = run_scalars(source, &["a", "b", "c", "d", "e", "f"]);
    assert_eq!(got, vec![1.0, 6.0, 2.0, 9.0, 1.0, 9.0]);
}

#[test]
fn sparse_comparison_operators() {
    let source = r#"R = sparse([1 2 3], [2 3 1], [1 2 3], 3, 3); a = nnz(R ~= 0); b = nnz(R == 0);
c = nnz(R > 1);"#;
    let got = run_scalars(source, &["a", "b", "c"]);
    assert_eq!(got, vec![3.0, 6.0, 2.0]);
}

#[test]
fn double_of_complex_sparse_keeps_values() {
    let source = r#"Z = sparse([1 2i]); D = double(Z); a = double(issparse(D)); b = nnz(D);
c = imag(full(sum(D))); d = nnz(sparse([0 1i; 3 0]));"#;
    let got = run_scalars(source, &["a", "b", "c", "d"]);
    assert_eq!(got, vec![1.0, 2.0, 2.0, 2.0]);
}

#[test]
fn sparse_and_complex_right_hand_sides_in_indexed_assignment() {
    let source = r#"M = sparse(3, 3); M(2,:) = sparse([1 0 3]); a = full(M(2,3));
M(2,2) = 1i; b = imag(full(M(2,2))); c = double(issparse(M));
F = zeros(2, 2); F(:,1) = sparse([4; 5]); d = F(2,1); e = double(issparse(F));
G = zeros(2, 2); G(2,2) = sparse(7); g = G(2,2);"#;
    let got = run_scalars(source, &["a", "b", "c", "d", "e", "g"]);
    assert_eq!(got, vec![3.0, 1.0, 1.0, 5.0, 0.0, 7.0]);
}

#[test]
fn concatenation_keeps_logical_and_single_sparse_classes() {
    let source = r#"L = sparse([true; false]); R = [L L]; a = double(islogical(R)); b = double(issparse(R));
M = cat(2, sparse([1; 2]), true(2, 1)); c = double(issparse(M)); d = full(M(2, 2));
e = double(islogical(M)); V = [L; true(2, 1)]; f = double(islogical(V)); g = nnz(V);"#;
    let got = run_scalars(source, &["a", "b", "c", "d", "e", "f", "g"]);
    assert_eq!(got, vec![1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 3.0]);
}
