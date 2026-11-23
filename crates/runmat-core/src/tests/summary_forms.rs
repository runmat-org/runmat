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
    // Enumerations count members in declaration order.
    run_clean(
        &mut session,
        r#"classdef SummaryLevel
enumeration
    Low, Mid, High
end
end"#,
    );
    run_clean(
        &mut session,
        r#"e = [SummaryLevel.High; SummaryLevel.Low; SummaryLevel.High];
s = summary(e);
assert(isequal(fieldnames(s), {'Size';'Type';'Members';'Counts'}));
assert(isequal(s.Counts, [1; 0; 2]));
assert(s.Members(3) == SummaryLevel.High);"#,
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
