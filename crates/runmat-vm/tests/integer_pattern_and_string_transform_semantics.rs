#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::execute_source;

#[test]
fn compiled_pattern_counts_and_padding_preserve_exact_integer_controls() {
    execute_source(
        "letters = lettersPattern(uint64(2)); if ~matches(\"Ab\",letters) || matches(\"A1\",letters); error('lettersPattern failed'); end; wildcard = wildcardPattern(uint16(0)); if ~matches(\"\",wildcard) || matches(\"x\",wildcard); error('wildcardPattern failed'); end; padded = pad(\"x\",uint32(3)); if padded ~= \"x  \"; error('pad failed'); end;",
    )
    .expect("compiled documented pattern counts and padding");
}

#[test]
fn compiled_pattern_concatenation_selects_clip_variables() {
    execute_source(
        r#"
        p = "Var" + digitsPattern(1);
        assert(matches("Var٢", p));
        assert(~matches("Var²", p));
        assert(~matches("Var12", p));
        assert(~matches("XVar3", p));
        assert(~matches("Var1suffix", p));

        ending = regexpPattern("a|bc") + '.end';
        assert(matches("bc.end", ending));
        assert(~matches("a", ending));
        assert(~matches("bcXend", ending));
        assert(matches("A٢", pattern("A") + digitsPattern(1)));
        assert(2 + 3 == 5);

        T = array2table([8 9 10 11 12 13; -1 -2 -3 -4 -5 -6], ...
            'VariableNames', {'Var1','Var٢','Var12','XVar3','Var1suffix','Other'});
        C = clip(T,0,5,DataVariables="Var"+digitsPattern(1));
        assert(isequal(table2array(C), [5 5 10 11 12 13; 0 0 -3 -4 -5 -6]));

        alternatives = pattern("Var1") | "Other" | pattern("A|B");
        assert(matches("Other", alternatives) && matches("A|B", alternatives));
        assert(~matches("A", alternatives) && ~matches("Var12", alternatives));
        right = 'Var12' | pattern("XVar3");
        assert(matches("Var12", right) && matches("XVar3", right));
        direct = or(pattern("Var1"), 'Other');
        assert(matches("Var1", direct) && matches("Other", direct));
        directRight = or('Var12', pattern("Other"));
        assert(matches("Var12", directRight) && matches("Other", directRight));
        scoped = regexpPattern("a|bc") | digitsPattern(2);
        assert(matches("bc", scoped) && matches("12", scoped) && ~matches("x", scoped));
        spaced = regexpPattern("^ part [0-9]+ $ # trailing comment", FreeSpacing=true);
        assert(isequal(count(["PART12","xPART19"], spaced, IgnoreCase=true), [1 0]));
        token = extract("a P12 b", regexpPattern("p[0-9]+", IgnoreCase=true));
        assert(numel(token) == 1 && token(1) == "P12");
        assert(2 | 0);
        C = clip(T,0,5,DataVariables=alternatives);
        assert(isequal(table2array(C), [5 9 10 11 12 5; 0 -2 -3 -4 -5 0]));
        "#,
    )
    .expect("compiled Unicode pattern composition drives clip without changing other variables");
}

#[test]
fn compiled_string_control_extensions_are_available_only_in_runmat_mode() {
    {
        let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
        execute_source(
            "if ~startsWith(\"RunMat\",\"run\",\"IgnoreCase\",uint8(1)); error('startsWith failed'); end; k = strfind(\"mission\",\"s\",\"ForceCellOutput\",uint16(1)); if ~iscell(k) || ~isequal(k{1},[3 4]); error('strfind failed'); end; names = [\"Mary Butler\";\"Diana Lee\";\"James King\"]; pieces = split(names,\" \",uint32(1)); if ~isequal(size(pieces),[2 3]) || pieces(1,2) ~= \"Diana\" || pieces(2,3) ~= \"King\"; error('split failed'); end;",
        )
        .expect("compiled RunMat string-control extensions");
    }

    let _matlab = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    let starts_with_error =
        execute_source("tf = startsWith(\"RunMat\",\"run\",\"IgnoreCase\",uint8(1));")
            .expect_err("typed startsWith extension must be gated");
    assert_eq!(
        starts_with_error.identifier(),
        Some("RunMat:compatibility:StartsWithNumericIgnoreCaseExtension")
    );
    let strfind_error =
        execute_source("k = strfind(\"mission\",\"s\",\"ForceCellOutput\",uint8(1));")
            .expect_err("typed strfind extension must be gated");
    assert_eq!(
        strfind_error.identifier(),
        Some("RunMat:compatibility:StrfindTypedForceCellOutputExtension")
    );
    let split_error = execute_source("s = split(\"Mary Butler\",\" \",uint8(1));")
        .expect_err("typed split dimension extension must be gated");
    assert_eq!(
        split_error.identifier(),
        Some("RunMat:compatibility:SplitTypedDimensionExtension")
    );
}

#[test]
fn compiled_matlab_mode_keeps_documented_logical_and_double_forms() {
    let _matlab = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    execute_source(
        "if ~startsWith(\"RunMat\",\"run\",\"IgnoreCase\",true); error('logical startsWith failed'); end; k = strfind(\"mission\",\"s\",\"ForceCellOutput\",1); if ~iscell(k) || ~isequal(k{1},[3 4]); error('double strfind failed'); end; parts = split(\"Mary Butler\",\" \",1); if ~isequal(size(parts),[2 1]); error('double split failed'); end;",
    )
    .expect("compiled documented MATLAB-compatible forms");
}
