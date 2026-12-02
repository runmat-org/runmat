//! A bare name that is neither a variable nor a function known when the
//! script compiles resolves when the statement runs (MATLAB R2026a). Path
//! and current-folder resolution is covered in runmat-core
//! (`bare_name_resolves_against_path_and_folder_when_the_statement_runs`).

#[test]
fn unresolved_bare_name_compiles_and_reports_matlab_error_when_it_runs() {
    let source = "before = 1;\n\
         try\n  c = bugfix_r5_undefined_name;\ncatch err\n  id = err.identifier;\n  msg = err.message;\nend\n\
         try\n  bugfix_r5_undefined_name;\ncatch err2\n  id2 = err2.identifier;\nend\n";
    let values = super::execute_source(source);
    assert!(super::has_exception_identifier(
        &values,
        "MATLAB:UndefinedFunction"
    ));
    let message = runmat_value::CharArray::new_row(
        "Unrecognized function or variable 'bugfix_r5_undefined_name'.",
    );
    assert!(
        values
            .iter()
            .any(|value| matches!(value, runmat_value::Value::CharArray(text) if text == &message)),
        "message: {values:?}"
    );
}
