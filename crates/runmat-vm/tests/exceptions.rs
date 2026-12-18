#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::execute_source;

fn is_char_row(value: &runmat_value::Value, text: &str) -> bool {
    matches!(value, runmat_value::Value::CharArray(chars)
        if chars.shape() == [1, text.encode_utf16().count()]
            && chars.data().iter().map(|unit| unit.raw()).eq(text.encode_utf16()))
}

#[test]
fn error_identifier_and_catch() {
    // Emit the message and ensure identifier/message are preserved exactly.
    let vars = execute_source(
        "try; error(\"RunMat:domainError\", \"bad\"); catch e; id = e.identifier; msg = e.message; combined = [e.identifier ':' e.message]; out_exc = e; end",
    )
    .unwrap();
    let has_id = vars.iter().any(|v| is_char_row(v, "RunMat:domainError"));
    let has_msg = vars.iter().any(|v| is_char_row(v, "bad"));
    let has_combined = vars
        .iter()
        .any(|v| is_char_row(v, "RunMat:domainError:bad"));
    let has_exc = vars.iter().any(|v| {
        matches!(
            v,
            runmat_value::Value::MException(me)
                if me.identifier == "RunMat:domainError" && me.message == "bad"
        )
    });
    assert!(has_exc && has_id && has_msg && has_combined);
}

#[test]
fn nested_try_catch_rethrow() {
    for call in ["rethrow(e)", "e.rethrow()", "e.rethrow"] {
        let source = format!("try; try; error('RunMat:oops','x'); catch e; {call}; end; catch f; assert(strcmp(f.identifier,'RunMat:oops') && strcmp(f.message,'x')); g=1; end");
        let vars = execute_source(&source).unwrap();
        assert!(
            vars.iter()
                .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 1.0).abs()<1e-9)),
            "{call}"
        );
    }
}

#[test]
fn rethrow_shorthand_uses_only_the_current_lexical_catch() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source("try; try; error('RunMat:outer','outer'); catch; try; error('RunMat:inner','inner'); catch; inner_id = 'RunMat:inner'; end; rethrow(); end; catch final; observed = final.identifier; end").unwrap();
    assert!(vars.iter().any(|value| is_char_row(value, "RunMat:outer")));
}

#[test]
fn rethrow_shorthand_rejects_stale_catch_after_exit() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let err = execute_source("try; error('RunMat:prior','prior'); catch; end; rethrow();")
        .expect_err("catch authority must end at lexical exit");
    assert_eq!(err.identifier(), Some("RunMat:rethrow:NoActiveCatch"));
}

#[test]
fn indirect_rethrow_shorthand_preserves_original_exception() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source("try; try; error('RunMat:indirect','original'); catch; feval('rethrow'); end; catch observed; id = observed.identifier; end").unwrap();
    assert!(vars
        .iter()
        .any(|value| is_char_row(value, "RunMat:indirect")));
}

#[test]
fn handle_rethrow_shorthand_inherits_current_catch() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source("try; try; error('RunMat:handle','original'); catch; callback = @rethrow; callback(); end; catch observed; id = observed.identifier; end").unwrap();
    assert!(vars.iter().any(|value| is_char_row(value, "RunMat:handle")));
}

#[test]
fn catch_and_multi_assign_propagation() {
    // Ensure catch-bound exception can be read and subsequent assignments proceed
    let vars = execute_source(
        "A=[1 2]; try; x=A(10); catch e; [m,id,ok] = deal(e.message, e.identifier, 1); end",
    )
    .unwrap();
    let has_ok = vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 1.0).abs()<1e-9));
    let has_id = vars
        .iter()
        .any(|v| is_char_row(v, "RunMat:IndexOutOfBounds"));
    assert!(has_ok && has_id);
}

#[test]
fn dot_access_identifier_and_message() {
    // err.identifier and err.message via dot syntax (LoadMember, not getfield);
    // use an index-out-of-bounds error so the try body always fires from the VM directly.
    let vars =
        execute_source("A=[1 2]; try; x=A(10); catch e; id=e.identifier; msg=e.message; ok=1; end")
            .unwrap();
    let catch_ran = vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 1.0).abs() < 1e-9));
    assert!(catch_ran, "catch block did not run");
    let has_id = vars
        .iter()
        .any(|v| is_char_row(v, "RunMat:IndexOutOfBounds"));
    let has_msg = vars.iter().any(|v| {
        matches!(v, runmat_value::Value::CharArray(chars)
            if chars.shape().first() == Some(&1)
                && !chars.data().is_empty()
                && !chars.data().iter().map(|unit| unit.raw()).eq("RunMat:IndexOutOfBounds".encode_utf16()))
    });
    assert!(
        has_id,
        "err.identifier did not produce a character row via dot access"
    );
    assert!(
        has_msg,
        "err.message did not produce a character row via dot access"
    );
}

#[test]
fn catch_index_error_and_continue() {
    // Index out of bounds on tensor, caught by try/catch
    let vars = execute_source(
        "A = [1 2;3 4]; try; x = A(10); catch e; id = e.identifier; msg = e.message; ok=1; end",
    )
    .unwrap();
    let has_ok = vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 1.0).abs()<1e-9));
    let has_id = vars
        .iter()
        .any(|v| is_char_row(v, "RunMat:IndexOutOfBounds"));
    assert!(has_ok && has_id);
}

#[test]
fn assert_compiled_integer_conditions_and_formatting_are_exact() {
    let vars = execute_source(
        "assert(int8([-128 127])); assert(int16([-32768 32767])); assert(int32([-2147483648 2147483647])); assert(int64([-7 9])); assert(uint8([1 255])); assert(uint16([1 65535])); assert(uint32([1 4294967295])); base = uint64(9007199254740992); assert(base + uint64([1 2])); zero_failed = 0; empty_failed = 0; nan_rejected = 0; complex_gated = 0; try; assert(uint64([1 0])); catch e; zero_failed = 1; end; try; assert(uint8([])); catch e; empty_failed = 1; end; try; assert(single(NaN)); catch e; nan_rejected = strcmp(e.identifier, 'RunMat:assertion:invalidCondition'); end; try; assert(1i); catch e; complex_gated = strcmp(e.identifier, 'RunMat:compatibility:AssertComplexConditionExtension'); end; try; assert(false, 'wide=%u', base + uint64(1)); catch e; formatted = e.message; end;",
    )
    .expect("compiled assert program");
    assert!(
        vars.iter()
            .filter(|value| {
                matches!(value, runmat_value::Value::Num(number) if *number == 1.0)
                    || matches!(value, runmat_value::Value::Bool(true))
            })
            .count()
            >= 4,
        "missing one or more assert failure-mode sentinels: {vars:?}"
    );
    assert!(vars
        .iter()
        .any(|value| is_char_row(value, "wide=9007199254740993")));

    let err = execute_source("out = assert(true);").expect_err("assert has no public output");
    assert_eq!(err.identifier(), Some("RunMat:assertion:TooManyOutputs"));
}

#[test]
fn errors_leave_for_and_while_loop_handlers() {
    for (source, identifier) in [
        ("for k=1:3, try, x=k; catch, error('stale:handler','late'); end, end, error('after:loop','stop');", "after:loop"),
        ("k=0; while k<3, try, k=k+1; catch, error('stale:handler','late'); end, end, error('after:loop','stop');", "after:loop"),
        ("n = 0; for k = 1:400, try, error('a:b', 'x %d', k); catch e, n = n + 1; if k == 300, error('c:d', 'stop'); end, end, end, n = -1;", "c:d"),
        ("n = 0; k = 0; while k < 400, k = k + 1; try, error('a:b', 'x'); catch e, n = n + 1; if k == 300, rethrow(e); end, end, end, n = -1;", "a:b"),
        ("n = 0; for k = 1:400, try, error('a:b', 'x'); catch e, n = n + 1; if k == 300, fprintf('%s %d\\n'); end, end, end, n = -1;", "RunMat:fprintf:InvalidFormat"),
        ("n = 0; for k = 1:400, try, v = [1 2 3]; w = v(5); catch e, n = n + 1; if k == 300, w = v(7); end, end, end, n = -1;", "RunMat:IndexOutOfBounds"),
    ] {
        let Err(error) = execute_source(source) else {
            panic!("{source} completed without an error");
        };
        assert_eq!(error.identifier(), Some(identifier), "{source}");
    }
    // The loop counter shows the catch ran exactly 300 times when the error
    // left the loop through an outer handler.
    let vars = execute_source(
        "n = 0; try, for k = 1:400, try, error('a:b', 'x'); catch e, n = n + 1; if k == 300, error('c:d', 'stop'); end, end, end, catch outer, m = n; end",
    )
    .unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if *n == 300.0)));
    // try without catch discards the error.
    let vars = execute_source(
        "n = 0; for k = 1:3, try, error('a:b', 'x'); end, n = n + 1; end, m = n * 10;",
    )
    .unwrap();
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if *n == 30.0)));
}
