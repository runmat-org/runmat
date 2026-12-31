#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::execute_source;

fn execute_named_tensor(source: &str, name: &str) -> runmat_value::Tensor {
    let bytecode = test_helpers::compile_source(source).expect("indexing fixture should compile");
    let slot = bytecode
        .var_names
        .iter()
        .find_map(|(&slot, variable)| (variable == name).then_some(slot))
        .expect("authored output should have a named slot");
    let vars = test_helpers::interpret(&bytecode).expect("indexing fixture should execute");
    match &vars[slot] {
        runmat_value::Value::Tensor(tensor) => tensor.clone(),
        other => panic!("expected {name} tensor, got {other:?}"),
    }
}

#[test]
fn logical_mask_write_rows_scalar_broadcast() {
    // Select rows by logical mask, assign scalar across all selected rows/cols
    let src = "A=[1 2; 3 4; 5 6]; A([true false true], :) = 7;";
    let vars = execute_source(src).unwrap();
    // Rows 1 and 3 all set to 7
    // Final A = [7 7; 3 4; 7 7] → column-major data [7 3 7 7 4 7]
    assert!(vars.iter().any(|value| matches!(value, runmat_value::Value::Tensor(tensor) if tensor.shape() == vec![3, 2] && tensor.materialize_f64() == vec![7.0, 3.0, 7.0, 7.0, 4.0, 7.0])));
}

#[test]
fn logical_mask_write_cols_exact_shape() {
    // Select columns 2 and 4 by mask and assign an exactly matching matrix.
    // Use explicit literal to avoid range parsing differences in reshape
    let src = "A=reshape([1 2 3 4 5 6 7 8],2,4); A(:, [false true false true]) = [8 8;9 9];"; // A is 2x4: columns are [1 2],[3 4],[5 6],[7 8]
    let vars = execute_source(src).unwrap();
    // Columns 2 and 4 replaced by [8;9]
    // Expected columns: [1 2], [8 9], [5 6], [8 9] → data col-major [1,2,8,9,5,6,8,9]
    assert!(vars.iter().any(|value| matches!(value, runmat_value::Value::Tensor(tensor) if tensor.shape() == vec![2, 4] && tensor.materialize_f64() == vec![1.0, 2.0, 8.0, 9.0, 5.0, 6.0, 8.0, 9.0])));
}

#[test]
fn mixed_mask_and_range_write_matrix_no_broadcast() {
    // Row mask with column range; rhs matches selection shape exactly
    let src = "A=[1 2 3; 4 5 6; 7 8 9]; A([true false true], 2:3) = [10 11; 12 13];";
    let vars = execute_source(src).unwrap();
    // After assignment: rows 1 and 3, cols 2..3 set to [[10,11];[12,13]] respecting column-major write
    // Final A row-major for intuition:
    // [1 10 11; 4 5 6; 7 12 13] → column-major data [1,4,7,10,5,12,11,6,13]
    assert!(vars.iter().any(|value| matches!(value, runmat_value::Value::Tensor(tensor) if tensor.shape() == vec![3, 3] && tensor.materialize_f64() == vec![1.0, 4.0, 7.0, 10.0, 5.0, 12.0, 11.0, 6.0, 13.0])));
}

#[test]
fn broadcast_invariants_scalar_to_submatrix() {
    // Scalar broadcasts across N-D selection
    let src = "A=reshape([1 2 3 4 5 6 7 8 9 10 11 12],3,4); A(1:2, 2:3) = 5;";
    let vars = execute_source(src).unwrap();
    // A initially col-major of 3x4: columns [1 2 3],[4 5 6],[7 8 9],[10 11 12]
    // After setting rows 1..2, cols 2..3 to 5:
    // Columns become: [1 5 3], [4 5 6]-> actually col2 [5 5 6]? Wait rows 1..2 become 5, row3 stays same.
    // Correct columns: c1=[1,2,3], c2=[5,5,6], c3=[5,5,9], c4=[10,11,12]
    assert!(vars.iter().any(|value| matches!(value, runmat_value::Value::Tensor(tensor) if tensor.shape() == vec![3, 4] && tensor.materialize_f64() == vec![1.0, 2.0, 3.0, 5.0, 5.0, 6.0, 5.0, 5.0, 9.0, 10.0, 11.0, 12.0])));
}

#[test]
fn prepared_stores_resolve_end_after_capturing_selector_widths() {
    execute_source(
        r#"
        x=zeros(4,3,2);
        c={2,1}; x(end,c{:})=9;
        assert(x(4,2,1)==9);
        x(1:2:end,c{:})=[5;7];
        assert(isequal(x(:,2,1),[5;0;7;9]));
        c={}; x(23:end,c{:})=[23 24];
        assert(x(23)==23 && x(24)==24);
        c={2}; d={1}; x(c{:},end,d{:})=11;
        assert(x(2,3,1)==11);
        s=struct(); s.x=x; s.x(2:end-1,c{:},d{:})=[8;6];
        assert(isequal(s.x(:,2,1),[5;8;6;9]));
    "#,
    )
    .expect("prepared assignments keep captured sequences for both end and the store");
}

#[test]
fn literal_end_ranges_use_expanded_selector_widths() {
    execute_source(
        r#"
        x=reshape(1:24,4,3,2);
        c={2,1};
        assert(isequal(x(2:end,c{:}),[6;7;8]));
        assert(isequal(x(1:2:end,c{:}),[5;7]));
        assert(x(end-1,c{:})==7);
        c={}; assert(isequal(x(22:end,c{:}),[22 23 24]));
        c={2}; d={1};
        assert(isequal(x(c{:},2:end,d{:}),[6 10]));
        assert(isequal(x(2:end-1,c{:},d{:}),[6;7]));
    "#,
    )
    .expect("range bounds follow the expanded axis, including linear indexing");
}

#[test]
fn end_arithmetic_range_store_linear_and_subscripted() {
    execute_source("s=struct();s.x={11,12;13,14};c={2,1};assert(s.x{c{:}}==13);s.x{c{:}}=19;assert(s.x{2,1}==19);").expect("ordered brace selectors expand cell contents");
    execute_source("x=reshape(1:12,2,3,2); c={1}; x(c{:},end)=81; c={1,2}; x(c{:},end)=82; c={}; x(c{:},end)=83; assert(x(11)==81 && x(9)==82 && x(12)==83);").expect("stores use the expanded selector width");
    execute_source("s=struct(); s.x=zeros(2,3); c={2}; s.x(c{:},end)=42; assert(s.x(2,3)==42);")
        .expect("nested prepared destination");
    execute_source("x=reshape(1:12,2,3,2); c={1}; assert(x(c{:},end)==11); c={1,2}; assert(x(c{:},end)==9); c={}; assert(x(c{:},end)==12); assert(x(end,c{:})==12); c={2,1}; assert(x(end,c{:})==4); c={2}; d={1}; assert(x(c{:},end,d{:})==6);").expect("end follows the expanded selector width");
    execute_source("c={}; c(2)={5}; c([4 5])={6,7}; assert(isempty(c{1}) && c{2}==5 && isempty(c{3}) && c{5}==7); a=[1 2;3 4]; assert(isequal(a(':'),a(:))); a(2)=missing; assert(isnan(a(2)) && a(3)==2);").expect("linear growth, full selection and numeric missing assignment");
    // Linear: vector with end arithmetic step
    let src = "A = 1:10; A(2:2:end-1) = [99 98 97 96];";
    let vars = execute_source(src).unwrap();
    // A indices 2,4,6,8 replaced → [1,99,3,98,5,97,7,96,9,10]
    // MATLAB 1:10 yields a row vector (1 x 10)
    assert!(vars.iter().any(|value| matches!(value, runmat_value::Value::Tensor(tensor) if tensor.shape() == vec![1, 10] && tensor.materialize_f64() == vec![1.0, 99.0, 3.0, 98.0, 5.0, 97.0, 7.0, 96.0, 9.0, 10.0])));

    // 2D subscripted with end arithmetic on a range dim
    let src2 = "A = reshape([1 2 3 4 5 6 7 8 9 10 11 12], 3,4); A(1:end-1, 3) = [42; 43];";
    let vars2 = execute_source(src2).unwrap();
    // Column 3 becomes [42,43,9]
    assert!(vars2.iter().any(|value| matches!(value, runmat_value::Value::Tensor(tensor) if tensor.shape() == vec![3, 4] && tensor.materialize_f64() == vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 42.0, 43.0, 9.0, 10.0, 11.0, 12.0])));
}

#[test]
fn gather_scatter_roundtrip_consistency() {
    // Gather selection then immediately scatter back; A should remain unchanged
    let src = r#"
        A = reshape([1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24], 3, 4, 2);
        S = A(1:2, 2:3, end);
        A(1:2, 2:3, end) = S;
    "#;
    let vars = execute_source(src).unwrap();
    // The final A tensor should equal original 1..24 layout because we wrote back the same slice
    let a = vars
        .iter()
        .filter_map(|v| {
            if let runmat_value::Value::Tensor(t) = v {
                Some(t)
            } else {
                None
            }
        })
        .find(|t| t.shape() == vec![3, 4, 2])
        .unwrap();
    // Original data 1..24 in column-major
    let expected: Vec<f64> = (1..=24).map(|x| x as f64).collect();
    assert_eq!(a.materialize_f64(), expected);
}

#[test]
fn fastpath_roundtrip_and_broadcast() {
    // Column-major round-trip: read, write full column/row using vector and scalar broadcasts
    let src = "A=reshape([1 2 3 4 5 6 7 8 9 10 11 12],3,4); C1=A(:,2); A(:,2)=[30;31;32]; B1=A; A(1,:)=100; B2=A; A(:,3)=7; B3=A;";
    let vars = execute_source(src).unwrap();
    // C1 == original second column [4;5;6]
    assert!(vars.iter().any(|v| matches!(v, runmat_value::Value::Tensor(t) if t.shape()==vec![3,1] && t.materialize_f64()==vec![4.0,5.0,6.0])));
    // After A(:,2)=[30;31;32], B1 reflects updated column in col-major
    assert!(vars.iter().any(|v| matches!(v, runmat_value::Value::Tensor(t) if t.shape()==vec![3,4] && t.materialize_f64()==vec![1.0,2.0,3.0,30.0,31.0,32.0,7.0,8.0,9.0,10.0,11.0,12.0])));
    // After A(1,:)=100, B2 has first row set across all columns (col-major indices 0,3,6,9)
    assert!(vars.iter().any(|v| matches!(v, runmat_value::Value::Tensor(t) if t.shape()==vec![3,4] && t.materialize_f64()[0]==100.0 && t.materialize_f64()[3]==100.0 && t.materialize_f64()[6]==100.0 && t.materialize_f64()[9]==100.0)));
    // After A(:,3)=7 (scalar broadcast), all entries in third column are 7
    assert!(vars.iter().any(|v| matches!(v, runmat_value::Value::Tensor(t) if t.shape()==vec![3,4] && t.materialize_f64()[6]==7.0 && t.materialize_f64()[7]==7.0 && t.materialize_f64()[8]==7.0)));
}

#[test]
fn negative_step_linear_index() {
    let src = "A = 1:10; B = A(10:-2:2);";
    let b = execute_named_tensor(src, "B");
    // MATLAB preserves numeric index array shape for linear indexing.
    assert_eq!(b.shape(), vec![1, 5]);
    assert_eq!(b.materialize_f64(), vec![10.0, 8.0, 6.0, 4.0, 2.0]);
}

#[test]
fn negative_step_2d_subscript_index() {
    let src = "A = reshape([1 2 3 4 5 6 7 8 9 10 11 12],3,4); B = A(3:-1:1, 4:-2:2);";
    let vars = execute_source(src).unwrap();
    let b = match &vars[1] {
        runmat_value::Value::Tensor(t) => t.clone(),
        other => panic!("expected B tensor, got {other:?}"),
    };
    assert_eq!(b.shape(), vec![3, 2]);
    // Column-major order preserves index order: rows [3,2,1] for cols [4,2]
    assert_eq!(b.materialize_f64(), vec![12.0, 11.0, 10.0, 6.0, 5.0, 4.0]);
}

#[test]
fn empty_row_selection() {
    let src = "A = reshape([1 2 3 4 5 6],3,2); B = A([], :);";
    let vars = execute_source(src).unwrap();
    let b = match &vars[1] {
        runmat_value::Value::Tensor(t) => t.clone(),
        other => panic!("expected B tensor, got {other:?}"),
    };
    assert_eq!(b.shape(), vec![0, 2]);
    assert_eq!(b.materialize_f64().len(), 0);
}

#[test]
fn empty_col_selection() {
    let src = "A = reshape([1 2 3 4 5 6],3,2); B = A(:, []);";
    let vars = execute_source(src).unwrap();
    let b = match &vars[1] {
        runmat_value::Value::Tensor(t) => t.clone(),
        other => panic!("expected B tensor, got {other:?}"),
    };
    assert_eq!(b.shape(), vec![3, 0]);
    assert_eq!(b.materialize_f64().len(), 0);
}

#[test]
fn empty_both_selection() {
    let src = "A = [1 2; 3 4]; B = A([], []);";
    let b = execute_named_tensor(src, "B");
    assert_eq!(b.shape(), vec![0, 0]);
    assert_eq!(b.materialize_f64().len(), 0);
}

#[test]
fn mixed_selectors_rows_vector_and_col_range() {
    let src = "A = reshape([1 2 3 4 5 6 7 8 9 10 11 12],3,4); B = A([1 3], 2:3);";
    let vars = execute_source(src).unwrap();
    let b = match &vars[1] {
        runmat_value::Value::Tensor(t) => t.clone(),
        other => panic!("expected B tensor, got {other:?}"),
    };
    assert_eq!(b.shape(), vec![2, 2]);
    assert_eq!(b.materialize_f64(), vec![4.0, 6.0, 7.0, 9.0]);
}

#[test]
fn gather_scatter_roundtrip_negative_step() {
    let src = r#"
		A = reshape([1 2 3 4 5 6 7 8 9 10 11 12],3,4);
		S = A(3:-1:1, 4:-2:2);
		A(3:-1:1, 4:-2:2) = S;
	"#;
    let vars = execute_source(src).unwrap();
    let a = vars
        .iter()
        .filter_map(|v| {
            if let runmat_value::Value::Tensor(t) = v {
                Some(t)
            } else {
                None
            }
        })
        .find(|t| t.shape() == vec![3, 4])
        .unwrap();
    let expected: Vec<f64> = (1..=12).map(|x| x as f64).collect();
    assert_eq!(a.materialize_f64(), expected);
}

#[test]
fn multidim_empty_mixes() {
    // 3D tensor; select empties across different dims and combinations
    let src = r#"
		A = reshape([1:24],3,4,2);
		B1 = A([], :, :);
		B2 = A(:, [], :);
		B3 = A(:, :, []);
		B4 = A([], 2:3, []);
	"#;
    let vars = execute_source(src).unwrap();
    let mut saw_b1 = false;
    let mut saw_b2 = false;
    let mut saw_b3 = false;
    let mut saw_b4 = false;
    for v in vars.values() {
        if let runmat_value::Value::Tensor(t) = v {
            if t.shape() == vec![0, 4, 2] && t.materialize_f64().is_empty() {
                saw_b1 = true;
            }
            if t.shape() == vec![3, 0, 2] && t.materialize_f64().is_empty() {
                saw_b2 = true;
            }
            if t.shape() == vec![3, 4, 0] && t.materialize_f64().is_empty() {
                saw_b3 = true;
            }
            if t.shape() == vec![0, 2, 0] && t.materialize_f64().is_empty() {
                saw_b4 = true;
            }
        }
    }
    assert!(saw_b1 && saw_b2 && saw_b3 && saw_b4);
}

#[test]
fn mixed_logical_mask_and_range_across_3d() {
    // Rows logical mask, columns range, third-dim logical mask
    let src = r#"
		A = reshape([1:24],3,4,2);
		rows = [true false true]; % rows 1 and 3
		cols = 2:3;     % columns 2 and 3
		planes = [false true]; % pick plane 2 only
		S = A(rows, cols, planes);
    "#;
    let vars = execute_source(src).unwrap();
    let s = match &vars[4] {
        runmat_value::Value::Tensor(t) => t.clone(),
        other => panic!("expected S tensor, got {other:?}"),
    };
    assert_eq!(s.shape(), vec![2, 2, 1]);
    // Expected from plane 2: col2 [16,17,18], col3 [19,20,21] selecting rows 1 & 3 => [16,18,19,21]
    assert_eq!(s.materialize_f64(), vec![16.0, 18.0, 19.0, 21.0]);
}

#[test]
fn scatter_broadcasts_negative_steps_and_degenerate_dims() {
    // Scalar broadcast over negative step range and degenerate one-element ranges
    let src = r#"
		A = reshape([1:24],3,4,2);
		A(3:-1:1, 3, 2) = 99;   % set col 3 in plane 2, all rows via negative step
		A(1:2:3, 2:2:2, 1) = [70;80]; % degenerate single column; two rows via step, explicit 2x1 rhs
	"#;
    let vars = execute_source(src).unwrap();
    let a = vars
        .iter()
        .filter_map(|v| {
            if let runmat_value::Value::Tensor(t) = v {
                Some(t)
            } else {
                None
            }
        })
        .find(|t| t.shape() == vec![3, 4, 2])
        .unwrap();
    // Validate A(3:-1:1,3,2)=99 set rows 1..3 in (col3, plane2)
    let rows = 3usize;
    let cols = 4usize;
    let idx = |r: usize, c: usize, p: usize| -> usize { (r) + c * rows + p * rows * cols }; // r,c,p are 0-based here
    assert_eq!(a.materialize_f64()[idx(0, 2, 1)], 99.0);
    assert_eq!(a.materialize_f64()[idx(1, 2, 1)], 99.0);
    assert_eq!(a.materialize_f64()[idx(2, 2, 1)], 99.0);
    // Validate A(1:2:3, 2, 1) = [70;80]
    assert_eq!(a.materialize_f64()[idx(0, 1, 0)], 70.0);
    assert_eq!(a.materialize_f64()[idx(2, 1, 0)], 80.0);
}

#[test]
fn fastpath_gather_multi_columns_and_rows() {
    let src = r#"
		A = reshape([1:12],3,4);
		C = A(:, [2 4]);
		R = A([1 3], :);
	"#;
    let vars = execute_source(src).unwrap();
    // C is columns 2 and 4 -> data [4 5 6 10 11 12]
    assert!(vars.iter().any(|v| matches!(v, runmat_value::Value::Tensor(t) if t.shape()==vec![3,2] && t.materialize_f64()==vec![4.0,5.0,6.0,10.0,11.0,12.0])));
    // R is rows [1 3] across all columns -> shape [2,4]; data per col-major: [1,3,4,6,7,9,10,12]
    assert!(vars.iter().any(|v| matches!(v, runmat_value::Value::Tensor(t) if t.shape()==vec![2,4] && t.materialize_f64()==vec![1.0,3.0,4.0,6.0,7.0,9.0,10.0,12.0])));
}

#[test]
fn fastpath_scatter_multi_columns_and_rows() {
    let src = r#"
		A = reshape([1:12],3,4);
		A(:, [2 4]) = [30 40; 31 41; 32 42];
		B = A;
		A([1 3], :) = 9; % broadcast row scalar over selected rows
		C = A;
	"#;
    let vars = execute_source(src).unwrap();
    // After column scatter, B should have col2=[30 31 32] and col4=[40 41 42]
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Tensor(t)
		if t.shape()==vec![3,4] && t.materialize_f64()==vec![1.0,2.0,3.0,30.0,31.0,32.0,7.0,8.0,9.0,40.0,41.0,42.0])));
    // After row scatter (rows 1 and 3 set to 9 across all columns), C reflects broadcasts
    let expected_c: Vec<f64> = vec![9.0, 2.0, 9.0, 9.0, 31.0, 9.0, 9.0, 8.0, 9.0, 9.0, 41.0, 9.0];
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Tensor(t)
		if t.shape()==vec![3,4] && t.materialize_f64()==expected_c)));
}

#[test]
fn function_single_output_scalar_expands_into_row_col_linear_slices() {
    let src = r#"
		function [x,y] = g(); x=7; y=8; end
		A = zeros(2,3);
		A(1, 2:3) = g(); % row slice
		B = A;
		C = zeros(3,2);
		C(1:2, 1) = g(); % column slice
		D = C;
		E = reshape([1:9],3,3);
		E([1 9]) = g();   % linear slice
		F = E;
	"#;
    let vars = execute_source(src).unwrap();
    // An ordinary RHS expression requests the first function output, which
    // then scalar-expands across the indexed destination.
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Tensor(t)
		if t.shape()==vec![2,3] && t.materialize_f64()==vec![0.0,0.0, 7.0,0.0, 7.0,0.0])));
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Tensor(t)
		if t.shape()==vec![3,2] && t.materialize_f64()[0]==7.0 && t.materialize_f64()[1]==7.0)));
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Tensor(t)
		if t.shape()==vec![3,3] && t.materialize_f64()[0]==7.0 && t.materialize_f64()[8]==7.0)));
}

#[test]
fn function_single_vector_output_assigns_slice_elements() {
    let vars =
        execute_source("function values = g(); values = [7,8]; end; A=zeros(1,3); A(2:3)=g();")
            .expect("one vector output should assign matching slice elements");
    assert!(vars.iter().any(|value| matches!(
        value,
        runmat_value::Value::Tensor(tensor)
            if tensor.shape() == vec![1, 3]
                && tensor.materialize_f64() == vec![0.0, 7.0, 8.0]
    )));
}

#[test]
fn cell_list_concatenation_assigns_row_col_linear_slices() {
    let src = r#"
		A = zeros(2,3);
		C = {7,8};
		A(1, 2:3) = [C{:}]; % explicitly concatenate the comma-separated list
		B = A;
		D = zeros(3,2);
		E = {11,12};
		D(1:2, 1) = [E{:}];
		F = D;
		G = reshape([1:9],3,3);
		H = {70,80};
		G([1 9]) = [H{:}];
		I = G;
	"#;
    let vars = execute_source(src).unwrap();
    // B row1 col2..3 set to 7,8
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Tensor(t)
		if t.shape()==vec![2,3] && t.materialize_f64()==vec![0.0,0.0, 7.0,0.0, 8.0,0.0])));
    // F col1 rows 1..2 set to 11,12
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Tensor(t)
		if t.shape()==vec![3,2] && t.materialize_f64()[0]==11.0 && t.materialize_f64()[1]==12.0)));
    // I indices 1 and 9 set to 70 and 80
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Tensor(t)
		if t.shape()==vec![3,3] && t.materialize_f64()[0]==70.0 && t.materialize_f64()[8]==80.0)));
}

#[test]
fn function_return_expansion_into_slice_with_empty() {
    let program = r#"
        function varargout = g(k)
            if k==0
                varargout = {};
            else
                varargout = {1,2,3};
            end
        end
        A = zeros(2,3);
        % Empty varargout under fixed single-output call currently surfaces arity mismatch.
        x = g(0);
    "#;
    let err = execute_source(program).expect_err("expected varargout arity mismatch");
    assert_eq!(err.identifier(), Some("RunMat:VarargoutMismatch"));
}

#[test]
fn cell_expansion_into_slice_with_degenerate_dims() {
    let program = r#"
        C = {10,20,30};
        A = zeros(1,3);
        % Expand by explicit indexing
        A(1,1) = C{1}; A(1,2) = C{2}; A(1,3) = C{3};
        s = sum(A(:));
    "#;
    let vars = execute_source(program).unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n-60.0).abs()<1e-9)));
}

#[test]
fn object_without_subsref_uses_default_parenthesis_indexing() {
    let program = r#"
        __register_test_classes();
        o = new_object('NoIdx'); % class without subsref
        x = o(1);
    "#;
    let values = execute_source(program).expect("default object indexing");
    assert!(values.iter().any(
        |value| matches!(value, runmat_value::Value::Object(object) if object.class_name().is(runmat_types::StaticClassIdentity::new("NoIdx")))
    ));
}

#[test]
fn object_without_subsasgn_uses_default_homogeneous_array_assignment() {
    let program = r#"
        __register_test_classes();
        o = new_object('NoIdx'); % class without subsasgn
        other = new_object('NoIdx');
        o(2) = other;
        n = numel(o);
    "#;
    let values = execute_source(program).expect("default object-array assignment");
    assert!(values
        .iter()
        .any(|value| matches!(value, runmat_value::Value::Num(number) if *number == 2.0)));
}

#[test]
fn cell_paren_range_end_and_colon_semantics() {
    let src = r#"
        C = {10, 20, 30, 40};
        B = C(2:end-1);
        C(2:end-1) = {200, 300};
        D = C(:);
    "#;
    let vars = execute_source(src).expect("cell selector flow should execute");

    let b = vars
        .iter()
        .find_map(|value| match value {
            runmat_value::Value::Cell(cell) if cell.shape == vec![1, 2] => Some(cell.clone()),
            _ => None,
        })
        .expect("expected B cell with row-vector shape");
    assert_eq!(b.data().len(), 2);
    assert!(
        matches!(&b.data()[0], runmat_value::Value::Num(n) if (*n - 20.0).abs() < f64::EPSILON)
    );
    assert!(
        matches!(&b.data()[1], runmat_value::Value::Num(n) if (*n - 30.0).abs() < f64::EPSILON)
    );

    let c_final = vars
        .iter()
        .find_map(|value| match value {
            runmat_value::Value::Cell(cell) if cell.shape == vec![1, 4] => Some(cell.clone()),
            _ => None,
        })
        .expect("expected final C cell");
    assert_eq!(c_final.data().len(), 4);
    assert!(
        matches!(&c_final.data()[0], runmat_value::Value::Num(n) if (*n - 10.0).abs() < f64::EPSILON)
    );
    assert!(
        matches!(&c_final.data()[1], runmat_value::Value::Num(n) if (*n - 200.0).abs() < f64::EPSILON)
    );
    assert!(
        matches!(&c_final.data()[2], runmat_value::Value::Num(n) if (*n - 300.0).abs() < f64::EPSILON)
    );
    assert!(
        matches!(&c_final.data()[3], runmat_value::Value::Num(n) if (*n - 40.0).abs() < f64::EPSILON)
    );

    let d = vars
        .iter()
        .rev()
        .find_map(|value| match value {
            runmat_value::Value::Cell(cell) => Some(cell.clone()),
            _ => None,
        })
        .expect("expected D cell");
    assert_eq!(d.shape, vec![4, 1]);
    assert_eq!(d.data().len(), 4);
}

#[test]
fn cell_brace_assignment_preserves_copied_cell_values() {
    let src = r#"
        C = {10, 20, 30};
        B = C;
        C{2} = 200;
    "#;
    let vars = execute_source(src).expect("cell brace assignment should execute");

    let copied = vars
        .iter()
        .find_map(|value| match value {
            runmat_value::Value::Cell(cell)
                if cell.shape == vec![1, 3]
                    && matches!(&cell.data()[1], runmat_value::Value::Num(n) if (*n - 20.0).abs() < f64::EPSILON) =>
            {
                Some(cell.clone())
            }
            _ => None,
        })
        .expect("expected copied cell with preserved second element");
    assert!(
        matches!(&copied.data()[0], runmat_value::Value::Num(n) if (*n - 10.0).abs() < f64::EPSILON)
    );
    assert!(
        matches!(&copied.data()[2], runmat_value::Value::Num(n) if (*n - 30.0).abs() < f64::EPSILON)
    );

    let updated = vars
        .iter()
        .find_map(|value| match value {
            runmat_value::Value::Cell(cell)
                if cell.shape == vec![1, 3]
                    && matches!(&cell.data()[1], runmat_value::Value::Num(n) if (*n - 200.0).abs() < f64::EPSILON) =>
            {
                Some(cell.clone())
            }
            _ => None,
        })
        .expect("expected updated cell with replaced second element");
    assert!(
        matches!(&updated.data()[0], runmat_value::Value::Num(n) if (*n - 10.0).abs() < f64::EPSILON)
    );
    assert!(
        matches!(&updated.data()[2], runmat_value::Value::Num(n) if (*n - 30.0).abs() < f64::EPSILON)
    );
}

#[test]
fn struct_transposes_preserve_records_and_swap_only_the_first_two_axes() {
    execute_source(
        r#"
s=struct('key',{1,3,5;2,4,6},'tag','x');
t=s.';
u=s';
assert(isequal(size(t),[3 2]));
assert(isequal(t,u));
assert(isequal([t.key],[1 3 5 2 4 6]));
assert(strcmp(u(3,2).tag,'x'));
assert(isequal(u',s));
v=reshape(s,[2 3 1]);
assert(isequal(size(v'),[3 2]));
w=reshape(s,[1 3 2]);
assert(isequal(size(pagetranspose(w)),[3 1 2]));
assert(isequal(size(struct('key',cell(0,3))'),[3 0]));
"#,
    )
    .expect("structure transposes should preserve records");
}
