#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::execute_source;

/// Run a program the way a session does: as the text of one source file.
/// Local functions are visible by name only inside their own file, and an
/// anonymous function's text comes from the source catalog, so these checks
/// need the program's source.
fn execute_source_file(
    source: &str,
) -> Result<runmat_runtime::execution::RootedValues, Box<runmat_runtime::RuntimeError>> {
    let bytecode = test_helpers::compile_source(source).map_err(Box::new)?;
    test_helpers::interpret_with_program_source(&bytecode, "/tmp/closures_source_file.m", source)
        .map_err(Box::new)
}

fn execute_source_with_extensions(
    source: &str,
) -> Result<runmat_runtime::execution::RootedValues, Box<runmat_runtime::RuntimeError>> {
    let _extensions = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    execute_source(source).map_err(Box::new)
}

#[test]
fn closure_simple_no_capture() {
    let vars = execute_source("f = @(x) x + 1; y = feval(f, 2);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 3.0).abs() < 1e-9)));
}

#[test]
fn closure_ignores_tilde_inputs() {
    // `@(~, y, ~)` takes three inputs and reads only the second.
    let vars = execute_source("f = @(~, y, ~) y * 10; r = f(1, 4, 9);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 40.0).abs() < 1e-9)));
}

#[test]
fn closure_captures_free_variables() {
    let vars = execute_source("a=1; b=2; f=@(x) x + a + b; y = feval(f, 3);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 6.0).abs() < 1e-9)));
}

#[test]
fn nested_closures_capture_outer() {
    let vars =
        execute_source("a=10; f=@(x) @(y) (x + y + a); g = feval(f, 2); r = feval(g, 3);").unwrap();
    // Expect 2 + 3 + 10 = 15
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 15.0).abs() < 1e-9)));
}

#[test]
fn feval_with_string_handle() {
    let vars = execute_source_with_extensions("r = feval('@max', 2, 5);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 5.0).abs() < 1e-9)));
}

#[test]
fn feval_with_string_handle_resolves_local_semantic_function() {
    let vars = execute_source_with_extensions(
        "function y = inc(x); y = x + 1; end; r = feval('@inc', 2);",
    )
    .unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 3.0).abs() < 1e-9)));
}

#[test]
fn feval_with_unresolved_string_handle_errors() {
    let err = execute_source_with_extensions("r = feval('@definitely_missing_callback', 1);")
        .expect_err("unresolved @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_string_handle_zero_output_errors() {
    let err = execute_source_with_extensions("feval('@definitely_missing_callback', 1);")
        .expect_err("unresolved @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_string_handle_multi_output_errors() {
    let err = execute_source_with_extensions("[a,b] = feval('@definitely_missing_callback', 1);")
        .expect_err("unresolved @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_string_handle_expand_errors() {
    let err = execute_source_with_extensions(
        "C = {1,2}; y = feval('@definitely_missing_callback', C{:});",
    )
    .expect_err("unresolved @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_string_handle_expand_zero_output_errors() {
    let err =
        execute_source_with_extensions("C = {1,2}; feval('@definitely_missing_callback', C{:});")
            .expect_err("unresolved @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_string_handle_expand_multi_output_errors() {
    let err = execute_source_with_extensions(
        "C = {1,2}; [a,b] = feval('@definitely_missing_callback', C{:});",
    )
    .expect_err("unresolved @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_qualified_string_handle_errors() {
    let err = execute_source_with_extensions("r = feval('@pkg.remote_inc', 1);")
        .expect_err("unresolved qualified @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_qualified_string_handle_zero_output_errors() {
    let err = execute_source_with_extensions("feval('@pkg.remote_inc', 1);")
        .expect_err("unresolved qualified @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_qualified_string_handle_multi_output_errors() {
    let err = execute_source_with_extensions("[a,b] = feval('@pkg.remote_inc', 1);")
        .expect_err("unresolved qualified @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_qualified_string_handle_expand_errors() {
    let err = execute_source_with_extensions("C = {1,2}; y = feval('@pkg.remote_inc', C{:});")
        .expect_err("unresolved qualified @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_qualified_string_handle_expand_zero_output_errors() {
    let err = execute_source_with_extensions("C = {1,2}; feval('@pkg.remote_inc', C{:});")
        .expect_err("unresolved qualified @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_with_unresolved_qualified_string_handle_expand_multi_output_errors() {
    let err = execute_source_with_extensions("C = {1,2}; [a,b] = feval('@pkg.remote_inc', C{:});")
        .expect_err("unresolved qualified @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_string_without_at_resolves_named_callable() {
    let vars = execute_source("r = feval('sin', 0);").expect("string name feval should succeed");
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 0.0).abs() < 1e-9)));
}

#[test]
fn feval_nonrow_char_handle_errors_with_identifier_contract() {
    let err =
        execute_source("r = feval(['@'; 's'], 0);").expect_err("non-row char handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:FevalHandleShapeInvalid"));
}

#[test]
fn str2func_and_func2str_round_trip_for_builtin_handle() {
    let vars = execute_source("f = str2func('sin'); name = func2str(f); y = feval(f, 0);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::CharArray(c) if c.row_string().as_deref() == Some("sin"))));
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if n.abs() < 1e-9)));
}

#[test]
fn func2str_non_handle_errors_with_identifier_contract() {
    let err =
        execute_source("name = func2str(1);").expect_err("func2str non-handle input should fail");
    assert_eq!(err.identifier(), Some("RunMat:Func2StrHandleTypeInvalid"));
}

#[test]
fn str2func_resolves_local_semantic_function_handle() {
    let vars = execute_source(
        "function y = inc(x); y = x + 1; end; f = str2func('inc'); r = feval(f, 2);",
    )
    .unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 3.0).abs() < 1e-9)));
}

#[test]
fn str2func_unresolved_external_callback_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('definitely_missing_callback'); y = feval(f, 1);")
        .expect_err("unresolved str2func callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_callback_zero_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('definitely_missing_callback'); feval(f, 1);")
        .expect_err("unresolved str2func callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_callback_multi_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('definitely_missing_callback'); [a,b] = feval(f, 1);")
        .expect_err("unresolved str2func callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_expand_callback_errors_without_legacy_fallback() {
    let err = execute_source(
        "f = str2func('definitely_missing_callback'); C = {1,2}; y = feval(f, C{:});",
    )
    .expect_err("unresolved str2func expanded callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_direct_call_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('definitely_missing_callback'); y = f(1);")
        .expect_err("unresolved str2func direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_direct_call_zero_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('definitely_missing_callback'); f(1);")
        .expect_err("unresolved str2func direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_direct_call_multi_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('definitely_missing_callback'); [a,b] = f(1);")
        .expect_err("unresolved str2func direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_expand_direct_call_errors_without_legacy_fallback() {
    let err =
        execute_source("f = str2func('definitely_missing_callback'); C = {1,2}; y = f(C{:});")
            .expect_err("unresolved str2func expanded direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_expand_direct_call_zero_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('definitely_missing_callback'); C = {1,2}; f(C{:});")
        .expect_err("unresolved str2func expanded direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_expand_direct_call_multi_output_errors_without_legacy_fallback() {
    let err =
        execute_source("f = str2func('definitely_missing_callback'); C = {1,2}; [a,b] = f(C{:});")
            .expect_err("unresolved str2func expanded direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_expand_zero_output_callback_errors_without_legacy_fallback() {
    let err =
        execute_source("f = str2func('definitely_missing_callback'); C = {1,2}; feval(f, C{:});")
            .expect_err("unresolved str2func expanded callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_unresolved_external_expand_multi_output_callback_errors_without_legacy_fallback() {
    let err = execute_source(
        "f = str2func('definitely_missing_callback'); C = {1,2}; [a,b] = feval(f, C{:});",
    )
    .expect_err("unresolved str2func expanded callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_callback_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); y = feval(f, 1);")
        .expect_err("unresolved qualified str2func callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_callback_zero_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); feval(f, 1);")
        .expect_err("unresolved qualified str2func callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_callback_multi_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); [a,b] = feval(f, 1);")
        .expect_err("unresolved qualified str2func callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_expand_callback_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); C = {1,2}; y = feval(f, C{:});")
        .expect_err("unresolved qualified str2func expanded callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_expand_zero_output_callback_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); C = {1,2}; feval(f, C{:});")
        .expect_err("unresolved qualified str2func expanded callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_expand_multi_output_callback_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); C = {1,2}; [a,b] = feval(f, C{:});")
        .expect_err("unresolved qualified str2func expanded callback should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_direct_call_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); y = f(1);")
        .expect_err("unresolved qualified str2func direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_direct_call_zero_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); f(1);")
        .expect_err("unresolved qualified str2func direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_direct_call_multi_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); [a,b] = f(1);")
        .expect_err("unresolved qualified str2func direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_expand_direct_call_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); C = {1,2}; y = f(C{:});")
        .expect_err("unresolved qualified str2func expanded direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_expand_direct_call_zero_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); C = {1,2}; f(C{:});")
        .expect_err("unresolved qualified str2func expanded direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_qualified_external_expand_direct_call_multi_output_errors_without_legacy_fallback() {
    let err = execute_source("f = str2func('pkg.remote_inc'); C = {1,2}; [a,b] = f(C{:});")
        .expect_err("unresolved qualified str2func expanded direct call should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn str2func_empty_name_errors_with_identifier_contract() {
    let err =
        execute_source("f = str2func('');").expect_err("empty str2func function name should fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameInvalid"));
}

#[test]
fn str2func_nontext_name_type_errors_with_identifier_contract() {
    let err = execute_source("f = str2func(1);")
        .expect_err("non-text str2func function name should fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameTypeInvalid"));
}

#[test]
fn str2func_nonrow_char_name_errors_with_identifier_contract() {
    let err = execute_source("f = str2func(['a'; 'b']);")
        .expect_err("non-row char-array str2func function name should fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameShapeInvalid"));
}

#[test]
fn fzero_accepts_anonymous_function() {
    let vars = execute_source("f = @(x) cos(x) - x; r = fzero(f, 0.5);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 0.7390851332).abs() < 1e-6)));
}

#[test]
fn fzero_accepts_optimset_options() {
    let vars = execute_source(
        "opts = optimset('TolX', 1e-10, 'Display', 'off'); r = fzero(@sin, [3 4], opts);",
    )
    .unwrap();
    assert!(vars.iter().any(
        |v| matches!(v, runmat_value::Value::Num(n) if (*n - std::f64::consts::PI).abs() < 1e-8)
    ));
}

#[test]
fn fzero_returns_optional_function_value() {
    let vars = execute_source(
        "f = @(x) x.^2 - 4; [x, fval] = fzero(f, [0 3]); ok = abs(x - 2) < 1e-6 && abs(fval) < 1e-6; swapped = abs(x) < 1e-6 && abs(fval - 2) < 1e-6; score = 0; if ok; score = score + 1; end; if swapped; score = score + 10; end;",
    )
    .unwrap();
    let ordered_ok = vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 1.0).abs() < 1e-12));
    assert!(ordered_ok, "expected ordered x/fval score of 1 in {vars:?}");
}

#[test]
fn integral_accepts_anonymous_function() {
    let vars = execute_source("q = integral(@(x) x.^2, 0, 1);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - (1.0 / 3.0)).abs() < 1e-8)));
}

#[test]
fn integral_accepts_named_function_handle() {
    let vars = execute_source("q = integral(@sin, 0, pi);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 2.0).abs() < 1e-7)));
}

#[test]
fn quad_accepts_anonymous_function_with_legacy_forwarded_args() {
    let vars = execute_source("q = quad(@(x,a) a.*x, 0, 2, [], [], 3);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 6.0).abs() < 1e-8)));
}

#[test]
fn lsqcurvefit_accepts_anonymous_curve_model() {
    let vars = execute_source(
        "xdata = [0 1 2 3]; ydata = 2.*xdata + 1; p = lsqcurvefit(@(p,x) p(1).*x + p(2), [0;0], xdata, ydata);",
    )
    .unwrap();
    assert!(vars.iter().any(|v| {
        matches!(v, runmat_value::Value::Tensor(t) if t.shape() == vec![2, 1] && (t.materialize_f64()[0] - 2.0).abs() < 1e-5 && (t.materialize_f64()[1] - 1.0).abs() < 1e-5)
    }));
}

#[test]
fn lsqnonlin_accepts_anonymous_residual_function() {
    let vars =
        execute_source("r = @(x) [x(1)-2; x(2)-3; x(1)+x(2)-5]; x = lsqnonlin(r, [0;0]);").unwrap();
    assert!(vars.iter().any(|v| {
        matches!(v, runmat_value::Value::Tensor(t) if t.shape() == vec![2, 1] && (t.materialize_f64()[0] - 2.0).abs() < 1e-5 && (t.materialize_f64()[1] - 3.0).abs() < 1e-5)
    }));
}

#[test]
fn fminbnd_accepts_anonymous_function() {
    let vars = execute_source("x = fminbnd(@(x) (x-2).^2, 0, 5);").unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 2.0).abs() < 1e-3)));
}

#[test]
fn fminbnd_returns_optional_function_value() {
    let vars = execute_source("[x, fval] = fminbnd(@(x) (x-3).^2 + 1, 0, 5);").unwrap();
    let x_ok = vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 3.0).abs() < 1e-3));
    let fval_ok = vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 1.0).abs() < 1e-5));
    assert!(x_ok, "expected x ≈ 3 in {vars:?}");
    assert!(fval_ok, "expected fval ≈ 1 in {vars:?}");
}

#[test]
fn fminbnd_accepts_optimset_options() {
    let vars = execute_source(
        "opts = optimset('TolX', 1e-10, 'Display', 'off'); x = fminbnd(@cos, 0, pi, opts);",
    )
    .unwrap();
    assert!(vars.iter().any(
        |v| matches!(v, runmat_value::Value::Num(n) if (*n - std::f64::consts::PI).abs() < 1e-3)
    ));
}

#[test]
fn fsolve_accepts_anonymous_vector_function() {
    // The symmetric diagonal has a singular Jacobian and can terminate at a
    // stationary non-root. Use the same nonsingular seed as the runtime's
    // semantic callback witness; keep both original root residual oracles.
    let vars =
        execute_source("F = @(x) [x(1)^2 + x(2)^2 - 4; x(1)*x(2) - 1]; x = fsolve(F, [1.5; 0.5]);")
            .unwrap();
    assert!(vars.iter().any(|v| {
        if let runmat_value::Value::Tensor(t) = v {
            t.materialize_f64().len() == 2
                && (t.materialize_f64()[0] * t.materialize_f64()[0]
                    + t.materialize_f64()[1] * t.materialize_f64()[1]
                    - 4.0)
                    .abs()
                    < 1e-5
                && (t.materialize_f64()[0] * t.materialize_f64()[1] - 1.0).abs() < 1e-5
        } else {
            false
        }
    }));
}

#[test]
fn ode45_accepts_anonymous_rhs_function() {
    let vars = execute_source("y = ode45(@(t, y) -y, [0 1], 1);").unwrap();
    assert!(vars.iter().any(|v| {
        if let runmat_value::Value::Tensor(t) = v {
            t.cols() == 1 && (t.materialize_f64()[t.rows() - 1] - (-1.0_f64).exp()).abs() < 1e-2
        } else {
            false
        }
    }));
}

#[test]
fn ode23_accepts_two_output_assignment() {
    let vars = execute_source("[t, y] = ode23(@(t, y) -2*y, [0 0.25 0.5 1.0], 1);").unwrap();
    assert!(vars.iter().any(|v| {
        if let runmat_value::Value::Tensor(tensor) = v {
            tensor.cols() == 1
                && tensor.rows() == 4
                && (tensor.materialize_f64()[tensor.rows() - 1] - (-2.0_f64).exp()).abs() < 2e-2
        } else {
            false
        }
    }));
}

#[test]
fn nargin_and_nargout_report_declared_counts_of_handles_and_names() {
    execute_source_file(
        r#"
        function y = add2(a, b)
            y = a + b;
        end
        function [s, varargout] = spread(x, varargin)
            s = x;
            varargout = varargin;
        end
        function out = probe()
            out = [nargin('add2'), nargin(@spread), nargout('spread')];
        end
        assert(nargin(@(x, y) x + y) == 2);
        assert(nargin(@() 1) == 0);
        assert(nargin(@(~, y) y) == 2);
        assert(nargout(@(x) x) == -1);
        assert(nargin('add2') == 2);
        assert(nargin("add2") == 2);
        assert(nargin(@add2) == 2);
        assert(nargout(@add2) == 1);
        assert(nargin("plus") == 2 && nargin(@plus) == 2);
        assert(nargin('sin') == 1 && nargin(@sin) == 1);
        assert(nargin("max") == 4 && nargin(@max) == 4);
        assert(nargin('sprintf') == -2 && nargin(@sprintf) == -2);
        assert(nargin(@min) == 4);
        assert(nargin("memmapfile") == -2);
        assert(nargout(@max) == 2);
        assert(nargin(@spread) == -2);
        assert(nargout('spread') == -2);
        assert(isequal(probe(), [2, -2, -2]));
        "#,
    )
    .expect("declared counts");
}

#[test]
fn nargin_and_nargout_take_a_handle_from_a_member_argument() {
    // `nargin(s.f)` passes an argument that may expand to several values, so
    // it reaches the VM intrinsic through the expanded builtin call path.
    execute_source_file(
        r#"
        s = struct('f', @(a, b) a + b);
        assert(nargin(s.f) == 2);
        assert(nargout(s.f) == -1);
        c = {@(x) x};
        assert(nargin(c{1}) == 1);
        "#,
    )
    .expect("declared counts of member arguments");
}

#[test]
fn nargin_of_an_unknown_function_or_non_text_errors() {
    let err =
        execute_source("n = nargin('no_such_function_for_nargin');").expect_err("unknown function");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
    let err = execute_source("n = nargout(42);").expect_err("non-text input");
    assert_eq!(err.identifier(), Some("RunMat:InvalidInput"));
}

#[test]
fn func2str_returns_normalized_anonymous_text() {
    execute_source_file(
        r#"
        f = @(src, evt) disp(evt.EventName);
        assert(strcmp(func2str(f), '@(src,evt)disp(evt.EventName)'));
        assert(ischar(func2str(f)) && isrow(func2str(f)));
        k = 3;
        g = @(x) [x k] + 1;
        assert(strcmp(func2str(g), '@(x)[x,k]+1'));
        "#,
    )
    .expect("anonymous text");
}

#[test]
fn function_handle_member_assignment_creates_a_struct_from_an_undefined_root() {
    let vars = execute_source(
        "s.f = @(a,b) a+b; r = s.f(2,3); k = isstruct(s); t.g = @sin; t.h = @(x) x; n = numel(fieldnames(t));",
    )
    .expect("a member assignment to an undefined root creates a struct");
    for expected in [5.0, 1.0, 2.0] {
        assert!(
            vars.iter().any(|value| match value {
                runmat_value::Value::Num(n) => (*n - expected).abs() < 1e-9,
                runmat_value::Value::Bool(flag) => (expected - f64::from(*flag)).abs() < 1e-9,
                _ => false,
            }),
            "missing {expected}: {vars:?}"
        );
    }
}
