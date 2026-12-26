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

#[test]
fn cell_rows_join_a_table_in_vertical_concatenation() {
    let source = r#"T = table([1; 2], {'p'; 'q'}, 'VariableNames', {'x', 'y'});
U = [T; {3, 'r'}]; a = double(istable(U)); b = height(U); c = U.x(3); d = double(strcmp(U.y{3}, 'r'));
V = vertcat({0}, table(1)); e = double(istable(V)); f = height(V); g = V.Var1(1);"#;
    let got = run_scalars(source, &["a", "b", "c", "d", "e", "f", "g"]);
    assert_eq!(got, vec![1.0, 3.0, 3.0, 1.0, 1.0, 2.0, 0.0]);
    let narrow = "T = table([1; 2], [3; 4]); U = [T; {3}];";
    assert!(interpret(&compile_source(narrow).expect("source compiles")).is_err());
}

#[test]
fn stacked_tables_and_row_deletion_keep_metadata() {
    let source = r#"T = table([1; 2], [3; 4], 'VariableNames', {'x', 'y'}, 'RowNames', {'a', 'b'});
T.Properties.Description = 'first'; T.Properties.UserData = 5; T.Properties.VariableUnits = {'m', 's'};
U = [T; table(6, 5, 'VariableNames', {'y', 'x'})]; n = U.Properties.RowNames;
a = double(strcmp(n{2}, 'b')); b = double(strcmp(n{3}, 'Row3')); c = U.Properties.UserData;
d = double(strcmp(U.Properties.Description, 'first')); u = U.Properties.VariableUnits;
e = double(strcmp(u{2}, 's')); f = U.x(3); T(1, :) = []; g = T.Properties.UserData;
m = T.Properties.RowNames; h = double(strcmp(m{1}, 'b')); w = T.Properties.VariableUnits;
k = double(strcmp(w{1}, 'm'));"#;
    let got = run_scalars(source, &["a", "b", "c", "d", "e", "f", "g", "h", "k"]);
    assert_eq!(got, vec![1.0, 1.0, 5.0, 1.0, 1.0, 5.0, 5.0, 1.0, 1.0]);
    let duplicate = "T = table(1, 'RowNames', {'a'}); U = [T; T];";
    assert!(interpret(&compile_source(duplicate).expect("source compiles")).is_err());
}

#[test]
fn deleting_the_only_row_leaves_typed_empty_variables() {
    let source = r#"T = table(1, true, "s", 2i, int8(4)); T(1, :) = []; a = height(T); b = width(T);
c = double(islogical(T.Var2)); d = double(isstring(T.Var3)); e = double(isa(T.Var5, 'int8'));
f = size(T.Var1, 1); g = size(T.Var1, 2);"#;
    let got = run_scalars(source, &["a", "b", "c", "d", "e", "f", "g"]);
    assert_eq!(got, vec![0.0, 5.0, 1.0, 1.0, 1.0, 0.0, 1.0]);
}

#[test]
fn tables_without_variables_add_their_heights() {
    let source = r#"T = table([1; 2]); Z = T(:, []); U = [Z; Z]; a = height(U); b = width(U);"#;
    assert_eq!(run_scalars(source, &["a", "b"]), vec![4.0, 0.0]);
}

#[test]
fn row_deletion_requires_every_variable() {
    let partial = "T = table([1; 2], [3; 4]); T(1, [1 1]) = [];";
    assert!(interpret(&compile_source(partial).expect("source compiles")).is_err());
    let source = "T = table([1; 2], [3; 4]); T(1, [1 2 1]) = []; a = height(T);";
    assert_eq!(run_scalars(source, &["a"]), vec![1.0]);
}

#[test]
fn row_selection_and_deletion_keep_the_columns_of_a_cell_variable() {
    let source = r#"T = table({1, 2; 3, 4; 5, 6}); U = T([1 3], :); c = U.Var1; T(2, :) = []; k = T.Var1;
a = c{1, 1} * 1000 + c{1, 2} * 100 + c{2, 1} * 10 + c{2, 2};
b = k{1, 1} * 1000 + k{1, 2} * 100 + k{2, 1} * 10 + k{2, 2};"#;
    assert_eq!(run_scalars(source, &["a", "b"]), vec![1256.0, 1256.0]);
}

#[test]
fn stacked_timetables_concatenate_their_row_times() {
    let source = r#"A = timetable(datetime(2020, 1, [1; 2]), [10; 20], 'VariableNames', {'x'});
B = timetable(datetime(2020, 1, [5; 6; 7]), [50; 60; 70], 'VariableNames', {'x'});
C = [A; B]; a = height(C); b = sum(C.x); t = C.Properties.RowTimes; c = double(t(3) == datetime(2020, 1, 5));
d = numel(t); e = double(istimetable(C)); f = double(t(2) == datetime(2020, 1, 2));
Z = [A(:, []); B(:, [])]; g = height(Z); h = width(Z);"#;
    let got = run_scalars(source, &["a", "b", "c", "d", "e", "f", "g", "h"]);
    assert_eq!(got, vec![5.0, 210.0, 1.0, 5.0, 1.0, 1.0, 5.0, 0.0]);
    let untimed = "A = timetable(datetime(2020, 1, [1; 2]), [10; 20]); C = [A; {30}];";
    assert!(interpret(&compile_source(untimed).expect("source compiles")).is_err());
}

#[test]
fn row_selection_and_deletion_keep_all_pages_of_cell_and_string_variables() {
    let source = r#"A = reshape(1:8, [2 2 2]); T = table(reshape(num2cell(1:8), [2 2 2]), string(A), A);
U = T(2, :); T(1, :) = []; c = T.Var1; s = T.Var2;
a = double(isequal(size(c), [1 2 2])); b = double(isequal(size(s), [1 2 2]));
d = c{1, 1, 1} * 1000 + c{1, 2, 1} * 100 + c{1, 1, 2} * 10 + c{1, 2, 2};
e = double(isequal(s, string(A(2, :, :)))); f = double(isequal(T.Var3, A(2, :, :)));
g = double(isequal(U.Var1, c)); h = double(isequal(U.Var2, s));"#;
    assert_eq!(
        run_scalars(source, &["a", "b", "d", "e", "f", "g", "h"]),
        vec![1.0, 1.0, 2468.0, 1.0, 1.0, 1.0, 1.0]
    );
}
