#[path = "support/mod.rs"]
mod test_helpers;

use runmat_value::Value;
use test_helpers::{compile_source, interpret};

#[test]
fn builtins_without_sparse_kernels_run_on_full_copies() {
    let source = r#"S = sparse([1 2 3], [1 2 3], [4 -5 6.5]);
a = full(sum(sum(mod(S, 4)))); b = double(issparse(floor(S))); c = full(max(max(abs(S))));
d = nnz(triu(S)); e = full(sum(sum(real(S)))); f = double(issparse(S .^ 2));
g = full(sum(sum(S .^ 2)));"#;
    let bytecode = compile_source(source).expect("source compiles");
    let vars = interpret(&bytecode).expect("source executes");
    let got: Vec<f64> = ["a", "b", "c", "d", "e", "f", "g"]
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
        .collect();
    assert_eq!(got, vec![5.5, 1.0, 6.5, 3.0, 5.5, 1.0, 16.0 + 25.0 + 42.25]);
}
