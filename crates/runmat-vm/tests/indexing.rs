#[path = "support/mod.rs"]
mod test_helpers;

use runmat_value::{IntValue, IntegerStorage, Value};
use test_helpers::{compile_source, execute_source, interpret};

#[test]
fn empty_string_index_assignment_validates_rhs_and_keeps_values() {
    for source in [
        r#"S = ["a" "b"]; S([]) = "z"; T = S;"#,
        r#"S = ["a" "b"]; E = strings(0,1); S([]) = E; T = S;"#,
    ] {
        let bytecode = compile_source(source).expect("compile empty string assignment");
        let t_slot = bytecode
            .var_names
            .iter()
            .find_map(|(&slot, name)| (name == "T").then_some(slot))
            .expect("named T output slot");
        let vars = interpret(&bytecode).expect("scalar or compatible empty RHS");
        let Value::StringArray(output) = vars.get(t_slot).expect("assigned T string array") else {
            panic!(
                "T must retain string-array class, got {:?}",
                vars.get(t_slot)
            );
        };
        assert_eq!(output.shape, vec![1, 2]);
        assert_eq!(output.data(), vec!["a", "b"]);
    }
    for (source, expected) in [
        (
            r#"S = ["a" "b"]; S([]) = ["x" "y"];"#,
            "RunMat:ShapeMismatch",
        ),
        (
            r#"S = ["a" "b"]; S([]) = {42};"#,
            "RunMat:InvalidSliceAssignmentRhs",
        ),
    ] {
        let error = execute_source(source).expect_err("incompatible empty-selection RHS");
        assert_eq!(error.identifier(), Some(expected));
    }
}

#[test]
fn linear_index_and_end_keyword() {
    // v = A(end) and A(1) linear indexing
    let vars = execute_source("A=[1,2;3,4]; v1=A(1); v2=A(end);").unwrap();
    if let Value::Num(v1) = &vars[1] {
        assert_eq!(*v1, 1.0);
    } else {
        panic!("v1");
    }
    if let Value::Num(v2) = &vars[2] {
        assert_eq!(*v2, 4.0);
    } else {
        panic!("v2");
    }
}

#[test]
fn member_selectors_bind_end_and_preserve_argument_expansion() {
    for source in [
        "S=struct('x',reshape(1:12,3,4)); a=2; actual=S.x(:,a:end); assert(isequal(actual,reshape(4:12,3,3)));",
        "S=struct('x',reshape(1:12,3,4)); actual=S.x(end-1,end); assert(actual==11);",
        "S=struct('x',reshape(1:12,3,4)); c={2,4}; actual=S.x(c{1:end}); assert(actual==11);",
        "S=struct('x',reshape(1:12,3,4)); c={2}; actual=S.x(end-c{end}); assert(actual==10);",
    ] {
        execute_source(source).unwrap_or_else(|error| panic!("{source}: {error}"));
    }
    // This form needs runtime-expanded selector cardinality. Match ordinary
    // indexing's explicit refusal instead of resolving `end` against the wrong rank.
    let error =
        compile_source("S=struct('x',reshape(1:24,3,4,2)); c={2,3}; actual=S.x(c{1:end},1:end);")
            .expect_err("outer end with variable-width selectors requires dynamic cardinality");
    assert_eq!(error.identifier(), Some("RunMat:MirIndexContextInvalid"));
}

#[test]
fn logical_mask_indexing() {
    // A(logical([1 0 1 0])) over linearized A
    let vars = execute_source("A=[1,2;3,4]; idx=logical([1,0,1,0]); v=A(idx);").unwrap();
    // MATLAB uses column-major linearization: A(:) = [1;3;2;4], mask [1 0 1 0] selects [1,2]
    if let Value::Tensor(v) = &vars[2] {
        // The logical row supplies the orientation on a matrix.
        assert_eq!(v.shape(), vec![1, 2]);
        assert_eq!(v.materialize_f64(), vec![1.0, 2.0]);
    } else {
        panic!("v");
    }
}

#[test]
fn logical_mask_linear_indexing_preserves_source_vector_orientation() {
    // Vector-vector indexing follows A's orientation. Matrix sources and
    // matrix masks are covered separately below.
    for (source, shape) in [
        (
            "A=[10,20,30,40]; idx=logical([1,0,1,0]); v=A(idx);",
            vec![1, 2],
        ),
        (
            "A=[10,20,30,40]; idx=logical([1;0;1;0]); v=A(idx);",
            vec![1, 2],
        ),
        (
            "A=[10;20;30;40]; idx=logical([1,0,1,0]); v=A(idx);",
            vec![2, 1],
        ),
    ] {
        let vars = execute_source(source).unwrap();
        if let Value::Tensor(v) = &vars[2] {
            assert_eq!(v.shape(), shape, "{source}");
            assert_eq!(v.materialize_f64(), vec![10.0, 30.0]);
        } else {
            panic!("v");
        }
    }
}

#[test]
fn logical_mask_linear_indexing_matrix_mask_returns_column() {
    let vars = execute_source("A=[1,2;3,4]; idx=logical([1,0;0,1]); v=A(idx);").unwrap();
    // mask selects A(1,1) and A(2,2) in column-major linear order
    if let Value::Tensor(v) = &vars[2] {
        assert_eq!(v.shape(), vec![2, 1]);
        assert_eq!(v.materialize_f64(), vec![1.0, 4.0]);
    } else {
        panic!("v");
    }
}

#[test]
fn logical_mask_linear_indexing_all_false_returns_empty_row() {
    let vars = execute_source("A=[1,2;3,4]; idx=logical([0,0,0,0]); v=A(idx);").unwrap();
    if let Value::Tensor(v) = &vars[2] {
        assert_eq!(v.shape(), vec![1, 0]);
        assert!(v.materialize_f64().is_empty());
    } else {
        panic!("v");
    }
}

#[test]
fn short_linear_logical_masks_read_assign_and_delete_integer_arrays() {
    let vars = execute_source(
        "A = uint64([10 20 30 40]); \
         mask = logical([0 1]); \
         picked = A(mask); \
         A(mask) = uint64(99); \
         assigned = A; \
         A(mask) = []; \
         deleted = A;",
    )
    .expect("short logical read, assignment, and deletion");

    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor)
            if tensor.shape() == vec![1, 4]
                && tensor.integer_storage()
                    == Some(&IntegerStorage::U64(vec![10, 99, 30, 40]))
    )));
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor)
            if tensor.shape() == vec![1, 3]
                && tensor.integer_storage() == Some(&IntegerStorage::U64(vec![10, 30, 40]))
    )));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Int(IntValue::U64(20)))));
}

#[test]
fn linear_logical_false_overhang_is_ignored_but_true_overhang_rejects() {
    let vars = execute_source(
        "A = uint8([10 20 30]); \
         mask = logical([0 1 0 0 0]); \
         picked = A(mask);",
    )
    .expect("false logical overhang");
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Int(IntValue::U8(20)))));

    let error = execute_source(
        "A = uint8([10 20 30]); \
         mask = logical([0 0 0 1]); \
         picked = A(mask);",
    )
    .expect_err("true logical overhang must reject");
    assert_eq!(error.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn host_linear_indexing_accepts_gpu_backed_range_selector() {
    let vars = execute_source("a=length(1:10); k=floor(a/2)+1; x=(1:10)'; y=x(1:k);").unwrap();
    if let Value::Tensor(v) = &vars[3] {
        // Linear indexing of a vector preserves the source vector orientation.
        assert_eq!(v.shape(), vec![6, 1]);
        assert_eq!(v.materialize_f64(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    } else {
        panic!("y");
    }
}

#[test]
fn cell_paren_scalar_index_returns_cell_container() {
    let vars = execute_source("C={10,20,30}; D=C(2); x=D{1};").unwrap();
    let mut saw_container = false;
    let mut saw_unwrapped = false;
    for value in vars.values() {
        match value {
            Value::Cell(cell) if cell.data().len() == 1 => {
                if matches!(cell.data()[0].clone(), Value::Num(n) if (n - 20.0).abs() < 1e-9) {
                    saw_container = true;
                }
            }
            Value::Num(n) if (*n - 20.0).abs() < 1e-9 => saw_unwrapped = true,
            _ => {}
        }
    }
    assert!(
        saw_container,
        "expected C(2) to produce a 1x1 cell container"
    );
    assert!(
        saw_unwrapped,
        "expected D{{1}} to unwrap to numeric payload"
    );
}

#[test]
fn cell_paren_range_index_returns_cell_subset() {
    let vars = execute_source("C={1,2,3,4}; D=C(2:3); x=D{1}; y=D{2};").unwrap();
    let mut saw_subset = false;
    let mut saw_x = false;
    let mut saw_y = false;
    for value in vars.values() {
        match value {
            Value::Cell(cell) if cell.data().len() == 2 => {
                let first = cell.data()[0].clone();
                let second = cell.data()[1].clone();
                if matches!(first, Value::Num(n) if (n - 2.0).abs() < 1e-9)
                    && matches!(second, Value::Num(n) if (n - 3.0).abs() < 1e-9)
                {
                    saw_subset = true;
                }
            }
            Value::Num(n) if (*n - 2.0).abs() < 1e-9 => saw_x = true,
            Value::Num(n) if (*n - 3.0).abs() < 1e-9 => saw_y = true,
            _ => {}
        }
    }
    assert!(
        saw_subset,
        "expected C(2:3) to return a two-element cell subset"
    );
    assert!(
        saw_x && saw_y,
        "expected D{{1}} and D{{2}} values to be preserved"
    );
}

#[test]
fn character_range_start_uses_character_code() {
    let values = execute_source("A=1:5; s='x'; y=A(s:end);")
        .expect("character range start should use its character code");
    let Value::Tensor(selected) = &values[2] else {
        panic!("expected y to be an empty tensor, got {:?}", values[2]);
    };
    assert_eq!(selected.shape(), vec![1, 0]);
    assert!(selected.materialize_f64().is_empty());
}

#[test]
fn character_range_step_uses_character_code() {
    let values = execute_source("A=[37,42,55]; st='x'; y=A(1:st:end);")
        .expect("character range step should use its character code");
    assert!(matches!(&values[2], Value::Num(number) if *number == 37.0));
}

#[test]
fn scalar_store_index_rejects_negative_index() {
    let err =
        execute_source("A=[1,2,3]; A(-1)=0;").expect_err("negative scalar store index should fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn scalar_store_index_rejects_zero_index() {
    let err =
        execute_source("A=[1,2,3]; A(0)=0;").expect_err("zero scalar store index should fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn cell_paren_read_rejects_zero_index() {
    let err =
        execute_source("C={10,20,30}; D=C(0);").expect_err("zero cell paren index should fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn cell_paren_read_rejects_negative_index() {
    let err = execute_source("C={10,20,30}; D=C(-1);")
        .expect_err("negative cell paren index should fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn cell_brace_scalar_tensor_index_reads_value() {
    let vars = execute_source("C={10,20,30}; k=[2]; v=C{k};")
        .expect("scalar tensor cell index should execute");
    if let Value::Num(v) = &vars[2] {
        assert_eq!(*v, 20.0);
    } else {
        panic!("expected numeric cell value from scalar tensor index");
    }
}

#[test]
fn fractional_range_start_index_rejects_non_integer_selector() {
    let err = execute_source("A=[10,20,30,40,50]; y=A(1.5:4);")
        .expect_err("fractional range start should fail");
    assert_eq!(err.identifier(), Some("RunMat:UnsupportedIndexType"));
}

#[test]
fn fractional_range_step_index_rejects_non_integer_selector() {
    let err = execute_source("A=[10,20,30,40,50]; y=A(1:1.5:5);")
        .expect_err("fractional range step should fail");
    assert_eq!(err.identifier(), Some("RunMat:UnsupportedIndexType"));
}

#[test]
fn fractional_range_end_expression_truncates_range_bound() {
    let vars = execute_source("A=[10,20,30,40,50]; y=A(1:end/2);")
        .expect("fractional range end expression should execute");
    if let Value::Tensor(y) = &vars[1] {
        assert_eq!(y.shape(), vec![1, 2]);
        assert_eq!(y.materialize_f64(), vec![10.0, 20.0]);
    } else {
        panic!("expected tensor result for fractional range end expression");
    }
}

#[test]
fn fractional_range_end_expression_with_step_truncates_range_bound() {
    let vars = execute_source("A=[10,20,30,40,50]; y=A(1:2:end/2);")
        .expect("fractional range end expression with step should execute");
    if let Value::Num(y) = &vars[1] {
        assert_eq!(*y, 10.0);
    } else {
        panic!("expected scalar result for stepped fractional range end expression");
    }
}

#[test]
fn positive_range_index_rejects_upper_out_of_bounds_element() {
    let err = execute_source("A=[10,20,30,40,50]; y=A(4:6);")
        .expect_err("range containing upper out-of-bounds index should fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn positive_range_index_rejects_lower_out_of_bounds_element() {
    let err = execute_source("A=[10,20,30,40,50]; y=A(0:2);")
        .expect_err("range containing lower out-of-bounds index should fail");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn colon_assignment_grows_an_empty_matrix_from_the_rhs() {
    let cases: [(&str, Vec<usize>, Vec<f64>); 5] = [
        (
            "z = []; for k = 1:3, z(end+1,:) = [k k]; end; T = z;",
            vec![3, 2],
            vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        ),
        (
            "z = []; z(:,1) = [4; 5]; T = z;",
            vec![2, 1],
            vec![4.0, 5.0],
        ),
        (
            "z = []; z(2,:) = [6 7]; T = z;",
            vec![2, 2],
            vec![0.0, 6.0, 0.0, 7.0],
        ),
        ("z = []; z(end+1,:) = 5; T = z;", vec![1, 1], vec![5.0]),
        (
            "z = zeros(0, 3); z(:,2) = [1; 2]; T = z;",
            vec![2, 3],
            vec![0.0, 0.0, 1.0, 2.0, 0.0, 0.0],
        ),
    ];
    for (source, shape, data) in cases {
        let bytecode = compile_source(source).expect("compile growth");
        let t_slot = bytecode
            .var_names
            .iter()
            .find_map(|(&slot, name)| (name == "T").then_some(slot))
            .expect("named T output slot");
        let vars = interpret(&bytecode).unwrap_or_else(|error| panic!("{source}: {error}"));
        match vars.get(t_slot) {
            Some(Value::Tensor(tensor)) => {
                assert_eq!(tensor.shape(), shape.as_slice(), "{source}");
                assert_eq!(tensor.materialize_f64(), data, "{source}");
            }
            Some(Value::Num(value)) if shape == [1, 1] => assert_eq!(*value, data[0], "{source}"),
            other => panic!("{source}: {other:?}"),
        }
    }
}

#[test]
fn expanded_brace_selectors_preserve_the_outer_result_context() {
    for source in [
        "v={11,22,33}; m=struct('slot',2); assert(max(v{m.slot},19)==22);",
        "v={11,22,33}; m=struct('slot',[1 3]); assert(isequal([v{m.slot}],[11 33]));",
        "v={11,22,33}; k={2}; assert(max(v{k{1}},19)==22);",
        "v={11,22,33}; k={[2 3]}; assert(isequal([v{k{1}}],[22 33]));",
        "v={11,22,33}; k={1,2}; assert(max(v{k{:}},19)==22);",
        "v={11,22,33}; k={1,2}; a=v{k{:}}; assert(a==22);",
        "v={11,22;33,44}; k={2}; [a,b]=v{k{1},:}; assert(a==33 && b==44);",
        "v={11,22;33,44}; k={2,1}; assert(isequal([v{k{:}}],33));",
        "v={11,22;33,44}; k={2,1}; d={k}; assert(max(v{d{1}{:}},19)==33);",
    ] {
        execute_source(source).unwrap_or_else(|error| panic!("{source}: {error}"));
    }
}
