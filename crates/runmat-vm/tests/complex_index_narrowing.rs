#[path = "support/mod.rs"]
mod test_helpers;

use runmat_value::Value;
use test_helpers::{compile_source, interpret};

#[test]
fn complex_index_results_with_zero_imaginary_part_are_real() {
    let source = r#"A = [1 2 1i; 3 4 0]; a = double(isreal(A(:,1))); b = double(isreal(A(1,1)));
c = double(isreal(A(1,:))); d = double(isreal(A(2,:))); e = double(isreal(A(4)));
f = double(isreal(A(5)));"#;
    let bytecode = compile_source(source).expect("source compiles");
    let vars = interpret(&bytecode).expect("source executes");
    let got: Vec<f64> = ["a", "b", "c", "d", "e", "f"]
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
    assert_eq!(got, vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
}
