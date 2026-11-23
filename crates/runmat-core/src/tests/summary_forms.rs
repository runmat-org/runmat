//! summary over every R2026a input type, through the full executor.
use super::*;

fn run_clean(session: &mut RunMatSession, source: &str) {
    let outcome = execute_text_request(session, source).expect("execute summary program");
    assert!(
        !outcome.has_errors() && outcome.diagnostics.is_empty(),
        "{source}\n{:?}",
        outcome.diagnostics
    );
}

#[test]
fn summary_covers_text_temporal_counts_enumerations_and_function_statistics() {
    let mut session = RunMatSession::with_options(false, false).expect("session");
    // Text: char, cellstr and string default to NumMissing.
    run_clean(
        &mut session,
        r#"s = summary('a b');
assert(isequal(fieldnames(s), {'Size';'Type';'NumMissing'}));
assert(strcmp(s.Type, 'char') && isequal(s.NumMissing, sum(ismissing('a b'), 2)));
c = summary({'x'; ''; 'y'});
assert(strcmp(c.Type, 'cell') && isequal(c.NumMissing, sum(ismissing({'x'; ''; 'y'}))));
u = summary(["a"; "b"; "a"; missing], Statistics=["nummissing" "numunique" "mean"]);
assert(isequal(fieldnames(u), {'Size';'Type';'NumMissing';'NumUnique'}));
assert(isequal(u.NumUnique, 2));"#,
    );
    // Datetime: locations are datetimes, spreads are durations, TimeZone follows Type.
    run_clean(
        &mut session,
        r#"t = datetime(2024, [1; 2; 3], 1);
s = summary(t);
assert(isequal(fieldnames(s), {'Size';'Type';'TimeZone';'NumMissing';'Min';'Median';'Max';'Mean';'Std'}));
assert(strcmp(s.TimeZone, '') && isequal(s.NumMissing, 0));
assert(s.Min == t(1) && s.Median == t(2) && s.Max == t(3));
assert(isduration(s.Std));
assert(abs(hours(s.Std) - 24 * std([0; 31; 60])) < 1e-9);
r = summary(t, Statistics="range");
assert(isduration(r.Range) && days(r.Range) == 60);"#,
    );
    // calendarDuration defaults to NumMissing only.
    run_clean(
        &mut session,
        r#"s = summary(calmonths([1; 2]));
assert(isequal(fieldnames(s), {'Size';'Type';'NumMissing'}));
assert(strcmp(s.Type, 'calendarDuration') && s.NumMissing == 0);"#,
    );
    // Structured counts: logical True/False, categorical Categories/Counts.
    run_clean(
        &mut session,
        r#"s = summary([true; false; true]);
assert(isequal(fieldnames(s), {'Size';'Type';'True';'False'}));
assert(s.True == 2 && s.False == 1);
c = summary(categorical(["r"; "g"; "r"], ["g" "r" "u"]));
assert(isequal(c.Categories, {'g'; 'r'; 'u'}));
assert(isequal(c.Counts, [1; 2; 0]) && c.NumMissing == 0);
n = summary([1 1 2; 0 3 3], Statistics=["numunique" "nnz"]);
assert(isequal(n.NumUnique, [2 2 2]) && isequal(n.NNZ, [1 2 2]));"#,
    );
    // allstats selects every statistic that applies to the type.
    run_clean(
        &mut session,
        r#"s = summary(int8([1; 2; 4]), Statistics="allstats");
assert(~isfield(s, 'Std') && ~isfield(s, 'Var'));
assert(~isfield(s, 'Q1') && isfield(s, 'Mode') && isfield(s, 'Range') && isfield(s, 'NNZ'));
b = summary([true; false], Statistics="allstats");
assert(isequal(fieldnames(b), {'Size';'Type';'True';'False';'NumMissing';'NumUnique';'NNZ'}));
d = summary(datetime(2024, 1, [1; 2]), Statistics="allstats");
assert(~isfield(d, 'Sum') && ~isfield(d, 'Var') && isfield(d, 'Q3'));"#,
    );
    // Function-handle statistics: named handles keep their name, anonymous
    // handles are numbered, and a failing function is omitted.
    run_clean(
        &mut session,
        r#"s = summary([1; 2; NaN], Statistics={"min", @sum, @(x) numel(x), @(x) error('no')});
assert(isequal(fieldnames(s), {'Size';'Type';'Min';'sum';'Fun1'}));
assert(isnan(s.sum) && s.Fun1 == 3);"#,
    );
    // A table summarizes each variable with its type's statistics.
    run_clean(
        &mut session,
        r#"T = table(datetime(2024, 1, [1; 3]), {'a'; ''}, [true; true], 'VariableNames', {'When', 'Name', 'Flag'});
s = summary(T);
assert(isequal(s.When.Min, datetime(2024, 1, 1)));
assert(s.Name.NumMissing == 1 && s.Flag.True == 2);"#,
    );
}

#[test]
fn summary_counts_enumeration_members_in_declaration_order() {
    run_deep_semantic_test(|| {
        let _serial = cwd_lock();
        let classes = tempfile::TempDir::new().expect("class sources");
        std::fs::write(
            classes.path().join("SummaryLevel.m"),
            "classdef SummaryLevel\nenumeration\n    Low, Mid, High\nend\nend\n",
        )
        .expect("enumeration source");
        std::fs::write(
            classes.path().join("main.m"),
            r#"e = [SummaryLevel.High; SummaryLevel.Low; SummaryLevel.High];
s = summary(e);
assert(isequal(fieldnames(s), {'Size';'Type';'Members';'Counts'}));
assert(isequal(s.Counts, [1; 0; 2]));
assert(isa(s.Members, 'SummaryLevel'), class(s.Members));
assert(isequal(size(s.Members), [3 1]), mat2str(size(s.Members)));
assert(isequal(s.Members(3), SummaryLevel.High) && ~isequal(s.Members(1), SummaryLevel.High));
assert(isequal(e, [SummaryLevel.High; SummaryLevel.Low; SummaryLevel.High]));"#,
        )
        .expect("request source");
        let mut session = RunMatSession::with_options(false, false).expect("session");
        let main = classes.path().join("main.m");
        let outcome = execute_path_request(&mut session, main.to_string_lossy().as_ref())
            .expect("execute enumeration summary");
        assert!(
            !outcome.has_errors() && outcome.diagnostics.is_empty(),
            "{:?}",
            outcome.diagnostics
        );
    });
}
