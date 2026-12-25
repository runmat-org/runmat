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

fn run(source: &str) -> Result<Vec<Value>, runmat_runtime::RuntimeError> {
    interpret(&compile_source(source).expect("source compiles")).map(|vars| vars.to_vec())
}

fn assert_all_true(source: &str) {
    let bytecode = compile_source(source).expect("source compiles");
    let vars = interpret(&bytecode).expect("source executes");
    let slot = bytecode
        .var_names
        .iter()
        .find_map(|(&slot, name)| (name == "ok").then_some(slot))
        .expect("ok slot");
    let Some(Value::LogicalArray(ok)) = vars.get(slot) else {
        panic!("ok must be a logical row, got {:?}", vars.get(slot))
    };
    assert!(ok.data.iter().all(|&flag| flag != 0), "{:?}", ok.data);
}

#[test]
fn flips_and_rotations_of_sparse_matrices_stay_sparse() {
    assert_all_true(
        "A = [1 0; 2 3]; S = sparse(A);
ok = [issparse(flip(S)), issparse(flipud(S)), issparse(fliplr(S)), issparse(rot90(S)), ...
isequal(full(flip(S)), flip(A)), isequal(full(flipud(S)), flipud(A)), ...
isequal(full(fliplr(S)), fliplr(A)), isequal(full(rot90(S)), rot90(A))];",
    );
}

#[test]
fn expanding_builtins_do_not_densify_past_the_element_limit() {
    for call in [
        "diag(sparse(1,1,1,10000,1))",
        "diag(sparse(1,1,1,2,1), 10000)",
        "repmat(sparse(1,1,1,1000,1), 1, 100000)",
        "repmat(sparse(1,1,1,100,1), 1000)",
        "sparse(1,1,1,10000,1) + sparse(1,1,1,1,10000)",
        "repelem(sparse([1 0]), 34000000)",
        "repelem(sparse([1 0]), [35000000 35000000])",
        "repelem(sparse([1 0; 0 1]), 4200, 4200)",
        "repelem(sparse([1 0]), true, 1e9)",
        "repelem(sparse([1 0]), sparse(true), 1e9)",
        "magic(sparse(100000))",
        "linspace(sparse(0), 1, 1e9)",
        "colon(sparse(0), 1e-9, 1)",
        "randperm(sparse(1e9))",
        "perms(sparse(ones(1, 14)))",
    ] {
        assert!(run(&format!("x = {call};")).is_err(), "{call}");
    }
    assert_all_true(
        "S = sparse([1;0;2]); ok = [issparse(diag(S)), isequal(full(diag(S)), diag([1;0;2])), ...
isequal(full(repmat(S, 1, 2)), [1 1; 0 0; 2 2]), isequal(full(kron(S, S)), kron([1;0;2], [1;0;2]))];",
    );
}

#[test]
fn grid_size_estimates_use_the_number_of_outputs() {
    for call in [
        "[x, y, z] = meshgrid(sparse(1:1000));",
        "[x, y, z] = ndgrid(sparse(1:1000));",
    ] {
        assert!(run(call).is_err(), "{call}");
    }
    assert_all_true(
        "[x, y, z] = meshgrid(sparse(1:3)); [p, q] = meshgrid(sparse(1:3)); [a, b] = meshgrid(1:3);
ok = [isequal(size(x), [3 3 3]), isequal(z(1, 1, :), reshape(1:3, 1, 1, 3)), isequal(p, a), isequal(q, b), ...
isequal(linspace(sparse(0), 1, 3), [0 0.5 1]), isequal(magic(sparse(3)), magic(3))];",
    );
}

#[test]
fn sparse_transforms_to_more_than_two_dimensions_are_errors() {
    for call in [
        "reshape(sparse(eye(2)), 1, 2, 2)",
        "repmat(sparse(eye(2)), 1, 1, 2)",
    ] {
        assert!(run(&format!("x = {call};")).is_err(), "{call}");
    }
    assert_all_true(
        "ok = [issparse(reshape(sparse(eye(2)), 1, 4)), size(repmat(eye(2), 1, 1, 2), 3) == 2];",
    );
}

#[test]
fn forwarding_builtins_keep_the_compatibility_error_of_the_callee() {
    let _guard = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    for call in [
        "builtin('int8', sparse([1 0]))",
        "feval('int8', sparse([1 0]))",
    ] {
        let error = run(&format!("x = {call};")).expect_err(call);
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:SparseIntegerExtension"),
            "{call}"
        );
    }
    assert_all_true("ok = [issparse(builtin('floor', sparse([1.5 0]))), true];");
}

#[test]
fn repelem_of_a_small_sparse_matrix_uses_the_full_copy() {
    assert_all_true(
        "ok = [isequal(full(repelem(sparse([1 0]), 2)), [1 1 0 0]), ...
isequal(full(repelem(sparse([1 0]), [1 2])), [1 0 0]), isequal(full(repelem(sparse([1 2]), 2, 1)), [1 2; 1 2])];",
    );
}

#[test]
fn validateattributes_keeps_the_nonsparse_failure() {
    let error = run("validateattributes(sparse(eye(2)), {'double'}, {'nonsparse'});").unwrap_err();
    assert_eq!(error.identifier(), Some("MATLAB:expectedNonsparse"));
    run("validateattributes(sparse(eye(2)), {'double'}, {'nonempty', 'nonnegative', 'size', [2 2]});")
        .unwrap();
}

#[test]
fn a_sparse_control_argument_does_not_make_full_data_sparse() {
    assert_all_true(
        "A = [1 2; 3 4]; B = reshape(A, sparse([1 4])); C = sum(A, sparse(2));
ok = [~issparse(B), isequal(B, [1 3 2 4]), ~issparse(C), isequal(C, [3; 7]), ...
issparse(reshape(sparse(A), sparse([1 4]))), issparse(A .^ sparse(A))];",
    );
}

#[test]
fn one_element_sparse_operands_keep_a_sparse_result() {
    assert_all_true(
        "S = sparse(2.5); F = floor(S); N = isnan(S); t = false; if F && ~N; t = true; end
ok = [issparse(F), full(F) == 2, issparse(sqrt(sparse(-4))), issparse(N), islogical(N), t];",
    );
}
