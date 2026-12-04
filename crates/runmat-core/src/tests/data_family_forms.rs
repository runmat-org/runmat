//! paddata, writestruct and extract over their documented R2026a forms,
//! through the full executor.
use super::data_family_programs::*;
use super::*;

fn run_clean(session: &mut RunMatSession, source: &str) {
    let outcome = execute_text_request(session, source).expect("execute program");
    assert!(
        !outcome.has_errors() && outcome.diagnostics.is_empty(),
        "{source}\n{:?}",
        outcome.diagnostics
    );
}

/// Every example and option on www.mathworks.com/help/matlab/ref/paddata.html.
#[test]
fn paddata_documented_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    // Vectors, matrices and N-D arrays; never trims.
    run_clean(&mut session, PADDATA_ARRAYS);
    // Patterns and sides.
    run_clean(&mut session, PADDATA_PATTERNS);
    // Text, cells and structures.
    run_clean(&mut session, PADDATA_CONTAINERS);
    // Tables and timetables pad each variable; row names and row times extend.
    run_clean(&mut session, PADDATA_TABLES);
}

/// Forms on www.mathworks.com/help/matlab/ref/string.extract.html.
/// Timetable row axes: regular datetime and duration times extend by their
/// step; irregular times have no step to extend.
#[test]
fn paddata_timetable_row_axes() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, PADDATA_ROW_AXES);
}

#[test]
fn extract_documented_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, EXTRACT_FORMS);
}

/// Forms on www.mathworks.com/help/matlab/ref/writestruct.html.
#[test]
fn writestruct_documented_forms() {
    let _serial = cwd_lock();
    let dir = tempfile::TempDir::new().expect("output folder");
    let folder = dir.path().to_string_lossy().replace('\'', "''");
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, &WRITESTRUCT_FORMS.replace("@DIR@", &folder));
}

/// Defects found in round 4: categorical geometry, readstruct file-type
/// selection by extension, and constructor variable names taken from the
/// caller's variables.
#[test]
fn data_owner_defects_from_round_four() {
    let _serial = cwd_lock();
    let dir = tempfile::TempDir::new().expect("output folder");
    let folder = dir.path().to_string_lossy().replace('\'', "''");
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(
        &mut session,
        &DATA_DEFECTS_ROUND_FOUR.replace("@DIR@", &folder),
    );
}

/// Missing string elements yield `<missing>` in every match column.
#[test]
fn extract_missing_string_input() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, EXTRACT_MISSING);
}

/// paddata on a table whose variable is itself a table (padded rows in both),
/// and on a timetable with zoned datetime row times (the elapsed step extends,
/// www.mathworks.com/help/matlab/ref/paddata.html "Timetable" input).
#[test]
fn paddata_nested_tables_and_zoned_row_times() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, PADDATA_NESTED_ZONED);
}

/// Duration arithmetic the data family relies on: transpose of duration,
/// datetime and calendarDuration arrays, abs of durations, and datetime minus
/// datetime returning a duration (www.mathworks.com/help/matlab/ref/duration.html,
/// .../datetime.html "Arithmetic").
#[test]
fn duration_transpose_abs_and_datetime_difference() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, DURATION_FORMS);
}

/// Zoned datetime components, construction and arithmetic.
#[test]
fn zoned_datetime_components_and_arithmetic() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, ZONED_DATETIME_FORMS);
}

/// grouptransform documented forms (www.mathworks.com/help/matlab/ref/grouptransform.html).
#[test]
fn grouptransform_documented_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, GROUPTRANSFORM_FORMS);
}

/// nominal documented forms (www.mathworks.com/help/stats/nominal.html).
#[test]
fn nominal_documented_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, NOMINAL_FORMS);
}

/// categorical paren indexing, assignment and deletion, and `categories`
/// (www.mathworks.com/help/matlab/ref/categorical.html).
#[test]
fn categorical_indexing_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, CATEGORICAL_INDEXING_FORMS);
}

/// Null assignment for every array class: row, column, page and linear
/// deletion (www.mathworks.com/help/matlab/math/removing-rows-or-columns-from-a-matrix.html).
#[test]
fn matrix_deletion_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, MATRIX_DELETION_FORMS);
}

/// corpusLanguage documented example and input forms
/// (www.mathworks.com/help/textanalytics/ref/corpuslanguage.html).
#[test]
fn corpus_language_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, CORPUS_LANGUAGE_FORMS);
}

/// timetable dimension names (www.mathworks.com/help/matlab/ref/timetable.html).
#[test]
fn timetable_dimension_names() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, TIMETABLE_DIMENSION_FORMS);
}

/// parquetwrite documented options and type mappings, and row names read
/// back (www.mathworks.com/help/matlab/ref/parquetwrite.html).
#[test]
fn parquetwrite_documented_forms() {
    let _serial = cwd_lock();
    let dir = tempfile::TempDir::new().expect("output folder");
    let folder = dir.path().to_string_lossy().replace('\'', "''");
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, &PARQUETWRITE_FORMS.replace("@DIR@", &folder));
    run_clean(
        &mut session,
        &PARQUETWRITE_READBACK.replace("@DIR@", &folder),
    );
}

/// date (www.mathworks.com/help/matlab/ref/date.html).
#[test]
fn date_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, DATE_FORMS);
}

/// calendar (www.mathworks.com/help/matlab/ref/calendar.html).
#[test]
fn calendar_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, CALENDAR_FORMS);
}

/// tabular superclass classification.
#[test]
fn tabular_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, TABULAR_FORMS);
}

/// uminus and uplus (www.mathworks.com/help/matlab/ref/double.uminus.html,
/// www.mathworks.com/help/matlab/ref/double.uplus.html).
#[test]
fn unary_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, UNARY_FORMS);
}

/// Sparse and half deletion through the shared geometry owner.
#[test]
fn deletion_leftover_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, DELETION_LEFTOVER_FORMS);
}

/// formattedDisplayText (www.mathworks.com/help/matlab/ref/formatteddisplaytext.html).
#[test]
fn formatted_display_text_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, FORMATTED_DISPLAY_TEXT_FORMS);
}

/// validateattributes (www.mathworks.com/help/matlab/ref/validateattributes.html).
#[test]
fn validate_attributes_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, VALIDATE_ATTRIBUTES_FORMS);
}

/// string/char of calendarDuration and datetime with a format.
#[test]
fn temporal_text_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, TEMPORAL_TEXT_FORMS);
}

/// Call-site argument names survive eval and evalc.
#[test]
fn evalc_callsite_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, EVALC_CALLSITE_FORMS);
}

/// Round 15 forms: command syntax, NaT, Format letters, temporal
/// concatenation, validatestring and readstruct types.
#[test]
fn round_fifteen_forms() {
    let _serial = cwd_lock();
    let dir = tempfile::TempDir::new().expect("output folder");
    let folder = dir.path().to_string_lossy().replace('\'', "''");
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, &ROUND_FIFTEEN_FORMS.replace("@DIR@", &folder));
}

/// Round 16 forms: a workspace variable from an earlier submission keeps
/// `x -1` an expression; calendarDuration display and indexing; zoned
/// datetime concatenation; H:m:s seconds.
#[test]
fn round_sixteen_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, "x16 = 5;");
    run_clean(&mut session, ROUND_SIXTEEN_FORMS);
}

/// Round 17 forms: N-D page headers, the scalar calendarDuration header and
/// application data on the root and figures.
#[test]
fn round_seventeen_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, ROUND_SEVENTEEN_FORMS);
}

/// Round 18 forms: Properties text lists are cell arrays of character
/// vectors and accept cellstr or string assignment.
#[test]
fn round_eighteen_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, ROUND_EIGHTEEN_FORMS);
}

/// Round 20 forms: character indexed and deleting assignment, and the
/// empty char display.
#[test]
fn round_twenty_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, ROUND_TWENTY_FORMS);
}

/// Round 21 forms: colon growth from an empty array, sort of string arrays
/// and categoricals.
#[test]
fn round_twenty_one_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, ROUND_TWENTY_ONE_FORMS);
}

/// Round 22 forms: dictionary keys/isKey/numEntries and categorical
/// isundefined called as functions.
#[test]
fn round_twenty_two_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, ROUND_TWENTY_TWO_FORMS);
}

/// Round 31 forms: sort, unique and issorted of cell arrays of character
/// vectors.
#[test]
fn round_thirty_one_forms() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    run_clean(&mut session, ROUND_THIRTY_ONE_FORMS);
}

/// The getSecret family against a session-memory vault: getSecret resolves in
/// expressions and functions, statement echoes are masked, and no command
/// output carries a stored value.
#[test]
fn secret_family_forms() {
    const VALUE: &str = "fixture-secret-9Z";
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let vault = std::rc::Rc::new(runmat_runtime::context::MemorySecretVault::new());
    // A native session starts with the machine vault (the OS credential
    // store), so the fixture never writes before the memory vault replaces it.
    // The fresh memory vault holds nothing yet.
    session.install_secret_vault(vault.clone());
    block_on(session.runtime_context().secret_vault_request(
        "getSecret",
        Some("Team/Api"),
        runmat_runtime::context::SecretVaultRequest::Read(
            runmat_runtime::context::SecretName::parse("Team/Api").unwrap(),
        ),
    ))
    .expect_err("the installed memory vault starts empty");
    block_on(session.runtime_context().secret_vault_request(
        "setSecret",
        None,
        runmat_runtime::context::SecretVaultRequest::Write {
            name: runmat_runtime::context::SecretName::parse("Team/Api").unwrap(),
            value: runmat_runtime::context::SecretValue::new(VALUE.into()).unwrap(),
            overwrite: false,
        },
    ))
    .expect("store fixture");
    let source = r#"
getSecret("Team/Api")
getSecret("Team/Api");
v = getSecret("Team/Api")
assert(isstring(v) && strlength(v) == 17);
assert(strlength(getSecret('Team/Api')) == 17);
assert(startsWith(helper(), "fixture"));
assert(isSecret("Team/Api") && ~isSecret("team/api"));
setSecretMetadata("Team/Api", dictionary("Owner", {"ops"}));
setSecretMetadata("Team/Api", dictionary("Tier", {2}), WriteMode="merge");
m = getSecretMetadata("Team/Api");
assert(isequal(m("Owner"), {"ops"}));
t = listSecrets;
assert(height(t) == 1 && t.SecretName(1) == "Team/Api");
renameSecret("Team/Api", "Renamed");
removeSecretMetadata("Renamed", Keys="Tier");
m2 = getSecretMetadata("Renamed");
assert(isequal(m2("Owner"), {"ops"}));
try
    m2("Tier");
    error("expected Tier removed");
catch err
    assert(~strcmp(err.message, "expected Tier removed"));
end
removeSecret("Renamed");
assert(~isSecret("Renamed"));
try
    getSecret("Renamed");
    error("expected NotFound");
catch err
    assert(strcmp(err.identifier, "RunMat:getSecret:NotFound"));
end
function out = helper()
    out = getSecret("Team/Api");
end
"#;
    let outcome = execute_text_request(&mut session, source).expect("execute program");
    assert!(
        !outcome.has_errors() && outcome.diagnostics.is_empty(),
        "{:?}",
        outcome.diagnostics
    );
    let text = outcome
        .streams
        .iter()
        .map(|entry| entry.text.as_str())
        .collect::<String>();
    assert!(!text.contains(VALUE), "{text}");
    assert_eq!(text.matches("************").count(), 2, "{text}");
}
