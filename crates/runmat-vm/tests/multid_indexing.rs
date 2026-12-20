#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::{compile_source, execute_source, interpret};

#[test]
fn reshape_and_index_3d_element() {
    // Build a 2x3x2 tensor of values 1..12 and test a specific element
    let vars = execute_source("A = reshape([1 2 3 4 5 6 7 8 9 10 11 12], 2, 3, 2); x = A(1,2,2);")
        .unwrap();
    // A(1,2,2) with column-major reshape(2,3,2) is 9 in MATLAB semantics
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 9.0).abs() < 1e-9)));
}

/// MATLAB only drops *trailing* singleton dimensions. A(:, 2, :) on 3×4×5 → [3, 1, 5].
#[test]
fn slice_3d_non_trailing_singleton_shape() {
    let vars = execute_source("A = reshape(1:60, 3, 4, 5); S = A(:, 2, :);").unwrap();
    let runmat_value::Value::Tensor(t) = &vars[1] else {
        panic!("expected S tensor, got {:?}", vars[1]);
    };
    assert_eq!(
        t.shape(),
        vec![3, 1, 5],
        "A(:,2,:) on 3x4x5 should be [3, 1, 5]"
    );
}

/// A(1, 1, :) on 3×4×5 → [1, 1, 5], not [5, 1].
#[test]
fn slice_3d_leading_scalars_shape() {
    let vars = execute_source("A = reshape(1:60, 3, 4, 5); S = A(1, 1, :);").unwrap();
    let runmat_value::Value::Tensor(t) = &vars[1] else {
        panic!("expected S tensor, got {:?}", vars[1]);
    };
    assert_eq!(
        t.shape(),
        vec![1, 1, 5],
        "A(1,1,:) on 3x4x5 should be [1, 1, 5]"
    );
}

#[test]
fn slice_3d_trailing_singleton_dropped_for_vector_index() {
    let vars = execute_source("A = reshape(1:24, 3, 4, 2); S = A(:, :, [2]);").unwrap();
    let runmat_value::Value::Tensor(t) = &vars[1] else {
        panic!("expected S tensor, got {:?}", vars[1]);
    };
    assert_eq!(
        t.shape(),
        vec![3, 4],
        "A(:,:,[2]) should drop trailing singleton"
    );
}

#[test]
fn slice_3d_trailing_singleton_dropped_for_scalar_index() {
    let vars = execute_source("A = reshape(1:24, 3, 4, 2); S = A(:, :, 2);").unwrap();
    let runmat_value::Value::Tensor(t) = &vars[1] else {
        panic!("expected S tensor, got {:?}", vars[1]);
    };
    assert_eq!(
        t.shape(),
        vec![3, 4],
        "A(:,:,2) should drop trailing singleton"
    );
}

#[test]
fn mixed_selectors_basic_2d_range() {
    let vars = execute_source("A=[1 2 3; 4 5 6; 7 8 9]; sub = A(1:2, 2);").unwrap();
    // Should select first two rows of column 2: [2;5]
    let runmat_value::Value::Tensor(t) = &vars[1] else {
        panic!("expected sub tensor, got {:?}", vars[1]);
    };
    assert_eq!(t.materialize_f64(), vec![2.0, 5.0]);
}

#[test]
fn logical_mask_rows_select() {
    let bytecode = compile_source("A=[1 2; 3 4; 5 6]; sel = A([true false true], :);").unwrap();
    let slot = bytecode
        .var_names
        .iter()
        .find_map(|(&slot, name)| (name == "sel").then_some(slot))
        .unwrap();
    let vars = interpret(&bytecode).unwrap();
    // Inspect the authored output, not a private temporary or the original A.
    let sel = vars.get(slot).expect("named sel output");
    let runmat_value::Value::Tensor(t) = sel else {
        panic!("sel must remain a numeric tensor");
    };
    assert_eq!(t.shape(), vec![2, 2]);
    assert_eq!(t.materialize_f64(), vec![1.0, 5.0, 2.0, 6.0]);
}

#[test]
fn slice_assignment_column_and_row() {
    let src = "A=[1 2 3; 4 5 6]; A(:,2) = [8;9]; A(1,:) = [7 7 7];";
    let vars = execute_source(src).unwrap();
    // Final A should be [7 7 7; 4 9 6] -> column-major data [7 4 7 9 7 6]
    assert!(vars.iter().any(|value| matches!(value, runmat_value::Value::Tensor(tensor) if tensor.materialize_f64() == vec![7.0, 4.0, 7.0, 9.0, 7.0, 6.0])));
}

#[test]
fn indexed_assignment_rejects_nonscalar_singleton_expansion() {
    let error = execute_source("A = uint8([0 0; 0 0]); A(:, :) = uint8([5 6]);")
        .expect_err("nonscalar singleton expansion must reject");
    assert_eq!(error.identifier(), Some("RunMat:ShapeMismatch"));

    let vars = execute_source(
        "A = uint8([0 0; 0 0]); \
         A(:, :) = uint8([1 2; 3 4]); \
         exact = A; \
         A(:, :) = uint8(9); \
         scalar = A;",
    )
    .expect("exact and scalar indexed assignment");
    assert!(vars.iter().any(|value| matches!(
        value,
        runmat_value::Value::Tensor(tensor)
            if tensor.integer_storage()
                == Some(&runmat_value::IntegerStorage::U8(vec![1, 3, 2, 4]))
    )));
    assert!(vars.iter().any(|value| matches!(
        value,
        runmat_value::Value::Tensor(tensor)
            if tensor.integer_storage()
                == Some(&runmat_value::IntegerStorage::U8(vec![9, 9, 9, 9]))
    )));
}

#[test]
fn slice_assignment_3d_entire_slice() {
    let vars = execute_source("A = reshape([1 2 3 4 5 6 7 8 9 10 11 12], 2, 3, 2); Z = reshape([0 0 0 0 0 0], 2, 3); A(:, :, 1) = Z;").unwrap();
    // After assignment, first 2x3 slice zeros; the second slice remains [7..12]
    // Pick the 3D tensor (A), not the 2D Z
    let a = vars
        .iter()
        .filter_map(|v| {
            if let runmat_value::Value::Tensor(t) = v {
                Some(t)
            } else {
                None
            }
        })
        .find(|t| t.shape().len() == 3)
        .unwrap();
    {
        assert_eq!(a.shape(), vec![2, 3, 2]);
        // First slice (k=1) occupies every other element interleaved due to column-major strides across dims.
        // Check elements of second slice by recomputing indices rather than slicing contiguous range.
        let second_slice_vals = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut gathered = Vec::new();
        // For dim order [rows, cols, pages], column-major linear index = r-1 + (c-1)*rows + (p-1)*rows*cols
        let rows = 2usize;
        let cols = 3usize;
        let p = 2usize;
        for c in 1..=cols {
            for r in 1..=rows {
                let idx = (r - 1) + (c - 1) * rows + (p - 1) * rows * cols;
                gathered.push(a.materialize_f64()[idx]);
            }
        }
        assert_eq!(gathered, second_slice_vals);
    }
}

#[test]
fn gpu_slice_assignment_and_range_indexing() {
    runmat_accelerate::simple_provider::register_inprocess_provider();
    let vars =
        execute_source("A = gpuArray([1 2 3; 4 5 6]); A(:,2) = [8; 9]; B = gather(A(1:2, 2)); C = {11, 22}; k = gpuArray(2); assert(C{k} == 22); assert(isequal([C{gpuArray([2 1])}], [22 11]));")
            .expect("execute");
    let b_tensor = vars
        .iter()
        .filter_map(|value| match value {
            runmat_value::Value::Tensor(tensor) => Some(tensor),
            _ => None,
        })
        .find(|tensor| tensor.materialize_f64() == vec![8.0, 9.0])
        .expect("B tensor");

    assert_eq!(b_tensor.materialize_f64(), vec![8.0, 9.0]);
}

#[test]
fn gpu_range_end_indexing() {
    runmat_accelerate::simple_provider::register_inprocess_provider();
    let vars = execute_source("A = gpuArray([1 2 3; 4 5 6; 7 8 9]); B = gather(A(1:end-1, 2));")
        .expect("execute");

    let b_tensor = vars
        .iter()
        .filter_map(|value| match value {
            runmat_value::Value::Tensor(tensor) => Some(tensor),
            _ => None,
        })
        .find(|tensor| tensor.materialize_f64() == vec![2.0, 5.0])
        .expect("B tensor");

    assert_eq!(b_tensor.materialize_f64(), vec![2.0, 5.0]);
}

#[test]
fn gpu_range_end_assignment() {
    runmat_accelerate::simple_provider::register_inprocess_provider();
    let vars =
        execute_source("A = gpuArray([1 2 3 4]); A(1:end-1) = 9; B = gather(A);").expect("execute");

    let b_tensor = vars
        .iter()
        .filter_map(|value| match value {
            runmat_value::Value::Tensor(tensor) => Some(tensor),
            _ => None,
        })
        .find(|tensor| tensor.materialize_f64() == vec![9.0, 9.0, 9.0, 4.0])
        .expect("B tensor");

    assert_eq!(b_tensor.materialize_f64(), vec![9.0, 9.0, 9.0, 4.0]);
}

#[test]
fn gpu_integer_short_linear_logical_mask_preserves_residency_and_class() {
    runmat_accelerate::simple_provider::register_inprocess_provider();
    let vars = execute_source(
        "A = gpuArray(uint64([10 20 30 40])); \
         mask = logical([1 0 1]); \
         B = gather(A(mask)); \
         A(mask) = uint64([7 9]); \
         C = gather(A);",
    )
    .expect("gpu short logical read and assignment");

    assert!(vars.iter().any(|value| matches!(
        value,
        runmat_value::Value::Tensor(tensor)
            if tensor.shape() == vec![1, 2]
                && tensor.integer_storage()
                    == Some(&runmat_value::IntegerStorage::U64(vec![10, 30]))
    )));
    assert!(vars.iter().any(|value| matches!(
        value,
        runmat_value::Value::Tensor(tensor)
            if tensor.shape() == vec![1, 4]
                && tensor.integer_storage()
                    == Some(&runmat_value::IntegerStorage::U64(vec![7, 20, 9, 40]))
    )));
}

#[test]
fn gpu_integer_indexed_assignment_rejects_nonscalar_singleton_expansion() {
    runmat_accelerate::simple_provider::register_inprocess_provider();
    let error = execute_source(
        "A = gpuArray(uint8([0 0; 0 0])); \
         rhs = gpuArray(uint8([5 6])); \
         A(:, :) = rhs;",
    )
    .expect_err("gpu nonscalar singleton expansion must reject");
    assert_eq!(error.identifier(), Some("RunMat:ShapeMismatch"));
}
