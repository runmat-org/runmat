#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::compile_source;
use test_helpers::execute_source;

fn has_num(vars: &[runmat_value::Value], expected: f64) -> bool {
    vars.iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - expected).abs() < 1e-9))
}

fn execute_semantic_error(source: &str) -> runmat_runtime::RuntimeError {
    execute_source(source).expect_err("expected error")
}

#[test]
fn break_and_continue() {
    let vars = execute_source(
        r#"
            x=0;
            while 1;
                x=x+1;
                break;
                x=x+1;
            end
            total=0;
            for i=1:5
                if i==3, continue; end
                total=total+i;
            end
            assert(total==12);
            assert(isequal(1:3==2, [false true false]));
            assert(isequal(2<1:2:5, [false true true]));
        "#,
    )
    .unwrap();
    assert!(has_num(&vars, 1.0));
}

#[test]
fn elseif_executes_correct_branch() {
    let vars = execute_source(
        r#"
            x=2;
            if x-2;
                y=1;
            elseif x-1;
                y=2;
            else;
                y=3;
            end
        "#,
    )
    .unwrap();
    assert!(has_num(&vars, 2.0));
}

#[test]
fn switch_case_otherwise_executes_correct_branch() {
    // The parser expects line-based case/otherwise; use newlines
    let vars = execute_source(
        r#"
            x=2;
            y=0;
            switch x
                case 1
                    y=10;
                case 2
                    y=20;
                otherwise
                    y=30;
            end
        "#,
    )
    .unwrap();
    assert!(has_num(&vars, 20.0));
}

#[test]
fn try_catch_executes_try_body_when_no_error() {
    let vars = execute_source(
        r#"
            x=0;
            s=struct();
            name="dyn";
            try;
                s.(name)=3;
                x=1;
            catch e;
                x=2;
            end
            assert(s.dyn==3);
            try
                s.(name)=4;
                error('stop');
                s.(name)=5;
            catch
                assert(s.dyn==4);
            end
        "#,
    )
    .unwrap();
    assert!(has_num(&vars, 1.0));
}

#[test]
fn try_catch_catches_error_and_binds_identifier() {
    // Unknown builtin should raise; catch should bind 'e' and execute catch body
    let vars = execute_source(
        r#"
            x=0;
            try;
                nosuchbuiltin(1);
                x=99;
            catch e;
                x=2;
            end
        "#,
    )
    .unwrap();
    assert!(has_num(&vars, 2.0));
}

#[test]
fn try_catch_catches_error_from_semantic_function_call() {
    let vars = execute_source(
        r#"
            x = 0;
            try;
                y = local_fail();
                x = 99;
            catch e;
                x = 2;
            end
            function y = local_fail()
                nosuchbuiltin(1);
                y = 1;
            end
        "#,
    )
    .unwrap();
    assert!(has_num(&vars, 2.0));
}

#[test]
fn try_catch_protects_nested_control_flow_blocks() {
    let caught = execute_source(
        r#"
            x = -1;
            y = 0;
            try
                if x < 0
                    values = [1, 2];
                    z = values(3);
                end
                y = x + 1;
            catch e
                y = 7;
                id = e.identifier;
            end
        "#,
    )
    .expect("nested try block error must transfer to catch");
    assert!(has_num(&caught, 7.0));
    assert!(caught.iter().any(|value| {
        value
            == &runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                "RunMat:IndexOutOfBounds",
            ))
    }));

    let completed = execute_source(
        r#"
            x = 1;
            y = 0;
            try
                if x < 0
                    values = [1, 2];
                    z = values(3);
                end
                y = x + 1;
            catch
                y = 7;
            end
        "#,
    )
    .expect("nested try block success must leave the handler normally");
    assert!(has_num(&completed, 2.0));
}

#[test]
fn nested_break_and_continue_scopes() {
    let vars = execute_source(
        r#"
            x=0;
            for i=1:3;
                for j=1:3;
                    if j-2;
                        continue;
                    end;
                    if i-3;
                        break;
                    end;
                    x=x+1;
                end;
            end
            assert(x == 1);
            total = 0;
            for row = 1:3
                for first = 1:3
                    assert(first == 1);
                    break;
                end
                for col = [row 9; 10 20]
                    total = total + col(1);
                    break;
                end
                try
                    for k = 1:3
                        total = total + k;
                        error('stop');
                    end
                catch
                end
            end
            assert(total == 9);
        "#,
    )
    .unwrap();
    // Only when i==3 and j>=2 we hit break after skip; count = 1
    assert!(has_num(&vars, 1.0));
}

#[test]
fn for_loop_over_matrix_iterates_columns() {
    let vars = execute_source(
        r#"
            A = [1 2 3; 10 20 30];
            r.a = [1 1 2 3 3];
            r.c = {1, [], 2};
            hits = 0;
            for n = unique(r.a)
                if nnz(r.a == n) > 1 && any(ismember(1, r.c{n}))
                    hits = hits + 1;
                end
            end
            assert(hits == 1);
            top_sum = 0;
            bottom_sum = 0;
            for col = A;
                top_sum = top_sum + col(1);
                bottom_sum = bottom_sum + col(2);
            end
        "#,
    )
    .unwrap();
    assert!(has_num(&vars, 6.0));
    assert!(has_num(&vars, 60.0));
}

#[test]
fn range_variable_reassigned_scalar_iterates_one_column() {
    let vars = execute_source(
        "v = 1:3; total = 0; for f = v; total = total + f; end; \
         v = 7; for f = v; total = total + f; end; assert(total == 13);",
    )
    .expect("a reassigned scalar is a one-column iterable");
    assert!(has_num(&vars, 13.0));
}

#[test]
fn undefined_variable_raises_mex() {
    // MATLAB reports an undefined name when the statement runs.
    let err = execute_source("y = x + 1;").err().unwrap();
    assert_eq!(err.identifier(), Some("MATLAB:UndefinedFunction"));
    assert_eq!(err.message(), "Unrecognized function or variable 'x'.");
}

#[test]
fn block_comment_is_ignored() {
    let vars = execute_source("a = 1; %{ this is a\n block comment %} b = 2; c = a + b;").unwrap();
    // Expect c = 3 somewhere
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n-3.0).abs()<1e-9)));
}

#[test]
fn apostrophe_is_transpose_when_adjacent() {
    // Adjacent apostrophe after value is transpose
    let vars = execute_source(
        r#"
            A = [1 2; 3 4];
            B = A';
            s = sum(B(:));
            "#,
    )
    .unwrap();
    // sum is invariant under transpose: sum 10
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n-10.0).abs()<1e-9)));
}

#[test]
fn apostrophe_starts_char_array_when_not_adjacent() {
    // Non-adjacent apostrophe starts a char array, not transpose
    let vars = execute_source("A = [1 2]; \n s = 'hi';").unwrap();
    // Expect a CharArray or String present
    let has_text = vars.iter().any(|v| {
        matches!(
            v,
            runmat_value::Value::CharArray(_) | runmat_value::Value::String(_)
        )
    });
    assert!(has_text);
}

#[test]
fn apostrophe_conjugates_complex() {
    let vars = execute_source(
        r#"
            z = sqrt(-1);
            A = [1 z; 0 1];
            B = A';
            C = A.';
            b = imag(B);
            c = imag(C);
            b21 = b(2,1);
            c21 = c(2,1);
            "#,
    )
    .unwrap();
    let mut nums = vars.iter().filter_map(|value| match value {
        runmat_value::Value::Num(n) => Some(*n),
        _ => None,
    });
    let b21 = nums.find(|n| (*n + 1.0).abs() < 1e-9).unwrap_or(f64::NAN);
    let c21 = nums.find(|n| (*n - 1.0).abs() < 1e-9).unwrap_or(f64::NAN);
    assert!(
        (b21 + 1.0).abs() < 1e-9,
        "expected imag(B(2,1)) == -1, got {b21}"
    );
    assert!(
        (c21 - 1.0).abs() < 1e-9,
        "expected imag(C(2,1)) == 1, got {c21}"
    );
}

#[test]
fn too_many_inputs_mex() {
    let src = r#"
        function y = f(a)
            y = a+1;
        end
        r = f(1,2);
    "#;
    let err = execute_semantic_error(src);
    assert_eq!(err.identifier(), Some("RunMat:TooManyInputs"));
}

#[test]
fn too_many_outputs_mex() {
    let src = r#"
        function y = f(a)
            y = a+1;
        end
        [x1,x2] = f(1);
    "#;
    let err = execute_semantic_error(src);
    assert_eq!(err.identifier(), Some("RunMat:TooManyOutputs"));
}

#[test]
fn varargout_mismatch_mex() {
    let src = r#"
        function varargout = g()
            varargout = {1,2};
        end
        [a,b,c] = g();
    "#;
    let err = execute_semantic_error(src);
    assert_eq!(err.identifier(), Some("RunMat:VarargoutMismatch"));
}

#[test]
fn scalar_multidimensional_indexing_preserves_value() {
    let bytecode = compile_source("x = 5; y = x(1,1);").unwrap();
    let slot = bytecode
        .var_names
        .iter()
        .find_map(|(&slot, name)| (name == "y").then_some(slot))
        .unwrap();
    let values = test_helpers::interpret(&bytecode).expect("scalar indexing at one is legal");
    assert_eq!(values.get(slot), Some(&runmat_value::Value::Num(5.0)));
    let error = execute_semantic_error("x = 5; y = x(2,1);");
    assert_eq!(error.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn zero_step_index_range_is_empty() {
    let bytecode = compile_source("A = [1 2 3 4]; B = A(1:0:3);").unwrap();
    let slot = bytecode
        .var_names
        .iter()
        .find_map(|(&slot, name)| (name == "B").then_some(slot))
        .unwrap();
    let values = test_helpers::interpret(&bytecode).expect("zero step colon yields empty");
    let Some(runmat_value::Value::Tensor(value)) = values.get(slot) else {
        panic!("empty range must retain numeric array class");
    };
    assert_eq!(value.shape(), vec![1, 0]);
    assert!(value.materialize_f64().is_empty());
}

#[test]
fn unsupported_cell_index_type_mex() {
    // When length doesn't match or contains non 0/1 it falls back to indices, but 0 is invalid => out of bounds.
    // Force unsupported type by passing a string as index
    let src2 = "C = {1,2,3}; r = C{'a'};";
    let err2 = execute_semantic_error(src2);
    assert_eq!(err2.identifier(), Some("RunMat:CellIndexType"));
}
