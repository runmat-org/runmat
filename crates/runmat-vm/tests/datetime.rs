use runmat_value::Value;

#[path = "support/mod.rs"]
mod test_helpers;
use test_helpers::execute_source;

#[test]
fn datetime_construction_and_component_access_work_in_scripts() {
    let vars = execute_source(
        "d = datetime(2024, 3, 14); y = year(d); m = month(d); daynum = day(d); \
         todayText = date; explicitDate = date(); \
         assert(ischar(todayText) && isequal(size(todayText), [1 11])); \
         assert(ischar(explicitDate) && isequal(size(explicitDate), [1 11])); \
         assert(todayText(3) == '-' && todayText(7) == '-'); \
         assert(explicitDate(3) == '-' && explicitDate(7) == '-');",
    )
    .unwrap();

    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Object(obj) if obj.class_name().is(runmat_types::StaticClassIdentity::new("datetime")))));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 2024.0).abs() < f64::EPSILON)));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 3.0).abs() < f64::EPSILON)));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 14.0).abs() < f64::EPSILON)));
}

#[test]
fn datetime_string_and_indexing_work_for_arrays() {
    let vars = execute_source(
        "d = datetime([2024 2025], [1 6], [15 20]); d2 = d(2); y = year(d2); s = string(d);",
    )
    .unwrap();

    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 2025.0).abs() < f64::EPSILON)));
    assert!(vars.iter().any(|value| match value {
        Value::StringArray(array) => {
            array.data().iter().any(|text| text == "15-Jan-2024")
                && array.data().iter().any(|text| text == "20-Jun-2025")
        }
        _ => false,
    }));
}

#[test]
fn datetime_comparisons_and_format_assignment_work() {
    let vars = execute_source(
        "a = datetime(2024, 1, 1); \
         b = datetime(2024, 1, 2); \
         ok = a < b; \
         a.Format = 'yyyy-MM-dd'; \
         a.TimeZone = 'UTC'; \
         a.TimeZone = '+05:30'; \
         assert(hour(a)==5 && minute(a)==30); \
         a.TimeZone = ''; \
         assert(isempty(a.TimeZone) && hour(a)==5 && minute(a)==30); \
         c = char(a);",
    )
    .unwrap();

    // MATLAB's datetime relational operators return logical values.
    assert!(vars.iter().any(|value| matches!(value, Value::Bool(true))));
    assert!(vars.iter().any(|value| match value {
        Value::CharArray(array) => {
            let rendered: String = runmat_value::decode_utf16_code_units(array.data())
                .expect("valid UTF-16 text fixture");
            rendered.trim_end() == "2024-01-01"
        }
        _ => false,
    }));
}

#[test]
fn datetime_addition_and_subtraction_return_day_deltas() {
    let vars = execute_source(
        "t0 = datetime(2024, 4, 9); \
         t1 = t0 + 7; \
         delta = t1 - t0; \
         assert(isduration(delta) && days(delta) == 7); \
         assert(isequal(day(t0:t1), 9:16)); \
         assert(isequal(day(datetime(2024,1,31):calmonths(1):datetime(2024,3,31)),[31 29 31])); \
         edge = datetime(2024,2,29,23,59,59); \
         assert(isequal(day(edge:seconds(1):(edge+seconds(2))), [29 1 1])); \
         assert(isequal(seconds(seconds(3):seconds(-1):seconds(1)), [3 2 1])); \
         deltaDays = days(delta);",
    )
    .unwrap();

    // MATLAB returns the elapsed time between two datetimes as a duration.
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 7.0).abs() < f64::EPSILON)));
}

#[test]
fn datetime_subtraction_between_scalars_uses_object_overload_path() {
    let vars = execute_source(
        "t0 = datetime(2024, 4, 9); \
         t1 = datetime(2024, 4, 16); \
         delta = t1 - t0; \
         assert(isduration(delta) && days(delta) == 7); \
         deltaDays = days(delta);",
    )
    .unwrap();

    // MATLAB returns the elapsed time between two datetimes as a duration.
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 7.0).abs() < f64::EPSILON)));
}

#[test]
fn datetime_legacy_conversion_helpers_execute_in_scripts() {
    // Numeric serial-date operands to isbetween are a RunMat extension.
    let _extensions = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "n = datenum(2024, 3, 14); \
         v = datevec(n); \
         w = weekday(n); \
         e = eomday(2024, 2); \
         s = datestr(n, 'yyyy-mm-dd'); \
         assert(nweekdate(1, 6, 2021, 6) == 738311); \
         assert(nweekdate(1, 6, 2021, 6, 2) == 738318); \
         pairedFriday = nweekdate(1, 6, 2021, 6, 2, 'datetime'); \
         assert(isa(pairedFriday, 'datetime') && day(pairedFriday) == 11); \
         mayMondays = nweekdate(1, 2, [2019 2020 2021], 5, 0, 'datetime'); \
         assert(isequal(day(mayMondays), [6 4 3])); \
         fifth = nweekdate(5, [6; 1; 2], 2021, [6; 5; 5], [0; 2; 3], 'datetime'); \
         assert(isequal(year(fifth), [0; 2021; 0])); \
         assert(isequal(month(fifth), [12; 5; 12]) && isequal(day(fifth), [31; 30; 31])); \
         fifthSerial = nweekdate(5, [6; 1; 2], 2021, [6; 5; 5], [0; 2; 3], 'datenum'); \
         assert(isequal(fifthSerial, [0; datenum(2021, 5, 30); 0])); \
         ok = isbetween(n, n - 1, n + 1);",
    )
    .unwrap();

    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 5.0).abs() < f64::EPSILON)));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 29.0).abs() < f64::EPSILON)));
    assert!(vars.iter().any(|value| match value {
        Value::CharArray(array) => {
            let rendered: String = runmat_value::decode_utf16_code_units(array.data())
                .expect("valid UTF-16 text fixture");
            rendered.trim_end() == "2024-03-14"
        }
        _ => false,
    }));
}

#[test]
fn calendar_script_forms_select_display_or_matrix() {
    let vars = execute_source(
        r#"
        current = calendar;
        assert(isequal(size(current), [6 7]));
        leap = calendar(2024, 2);
        assert(isequal(size(leap), [6 7]) && leap(1,5) == 1 && leap(5,5) == 29);
        assert(isequal(leap, calendar(datetime(2024, 2, 29))));
        assert(isequal(leap, calendar("2024-02-29")));
        assert(isequal(leap, calendar('29-Feb-2024 23:00:00')));
        assert(isequal(leap, calendar('2024/02/29 23:59:59.999999')));
        assert(isequal(leap, calendar(datenum(2024, 2, 29))));
        stamp = 1709253000; % March 1 at 00:30 UTC, still February in New York.
        ny = datetime(stamp, 'ConvertFrom', 'posixtime', 'TimeZone', 'America/New_York');
        fixed = datetime(stamp, 'ConvertFrom', 'posixtime', 'TimeZone', '+05:30');
        assert(isequal(leap, calendar(ny)));
        assert(isequal(calendar(2024, 3), calendar(fixed)));
        missingDate = datetime(NaN, 'ConvertFrom', 'posixtime', 'TimeZone', 'UTC');
        rejected = false;
        try
            ignored = calendar(missingDate);
        catch
            rejected = true;
        end
        assert(rejected);
        printed = evalc("calendar(2024, 2);");
        quiet = evalc("assigned = calendar(2024, 2);");
        assert(strlength(quiet) == 0);
        "#,
    )
    .unwrap();

    // evalc returns a char row, as in MATLAB.
    let char_text = |value: &Value| match value {
        Value::CharArray(array) if array.rows == 1 => {
            runmat_value::decode_utf16_code_units(array.data()).ok()
        }
        _ => None,
    };
    assert!(vars
        .iter()
        .filter_map(char_text)
        .any(|rendered| rendered.lines().count() == 8
            && rendered
                .lines()
                .next()
                .is_some_and(|line| line.trim() == "Feb 2024")
            && rendered.lines().nth(1).is_some_and(|line| line
                .split_whitespace()
                .eq(["S", "M", "Tu", "W", "Th", "F", "S"]))
            && rendered.lines().nth(2).is_some_and(|line| line
                .split_whitespace()
                .eq(["0", "0", "0", "0", "1", "2", "3"]))));
}

#[test]
fn calendar_duration_helpers_execute_in_scripts() {
    let vars = execute_source(
        "t = datetime(2024, 1, 31); \
         c = calmonths(1); \
         shifted = t + c; \
         shifted.Format = 'yyyy-MM-dd'; \
         txt = char(shifted); \
         m = calmonths(c); \
         p = iscalendarduration(c); \
         anchor = datetime(2024, 6, 12); \
         cd = calendarDuration(0, [1 -2], [3 -4]); \
         cneg = cd.uminus(); cpos = cd.uplus(); \
         assert(isequal(size(cneg), [1 2]) && iscalendarduration(cneg)); \
         assert(all(anchor + cneg == anchor - cd)); \
         assert(all(anchor + uminus(cd) == anchor + (-cd))); \
         assert(all(anchor + uplus(cd) == anchor + (+cd))); \
         assert(all(anchor + cpos == anchor + cd)); \
         elapsed = days([1 -2]); elapsed.Format = 'hh:mm'; \
         dn = elapsed.uminus(); dp = elapsed.uplus(); \
         assert(isduration(dn) && isequal(size(dn), [1 2])); \
         assert(isequal(dn.Format, elapsed.Format) && isequal(dp.Format, elapsed.Format)); \
         assert(isequal(days(elapsed(1)), 1) && strcmp(elapsed.Format, 'hh:mm')); \
         assert(isequal(days(dn), [-1 2]) && isequal(days(dp), [1 -2])); \
         assert(isequal(days(uminus(elapsed)), days(-elapsed))); \
         assert(isequal(days(uplus(elapsed)), days(+elapsed)));",
    )
    .unwrap();

    assert!(vars.iter().any(|value| match value {
        Value::CharArray(array) => {
            let rendered: String = runmat_value::decode_utf16_code_units(array.data())
                .expect("valid UTF-16 text fixture");
            rendered.trim_end() == "2024-02-29"
        }
        _ => false,
    }));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 1.0).abs() < f64::EPSILON)));
    assert!(vars.iter().any(|value| matches!(value, Value::Bool(true))));
}

#[test]
fn business_day_helpers_execute_in_scripts() {
    let vars = execute_source(
        "f = fbusdate(2024, 6); \
         l = lbusdate(2024, 6); \
         span = daysdif(f, l); \
         count = days252bus(f, f + 3); \
         mask = isbusday([f f + 1]);",
    )
    .unwrap();

    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 739_406.0).abs() < f64::EPSILON)));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 25.0).abs() < f64::EPSILON)));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(n) if (*n - 4.0).abs() < f64::EPSILON)));
    assert!(vars.iter().any(|value| {
        matches!(value, Value::LogicalArray(mask) if mask.shape == vec![1, 2] && mask.data == vec![1, 1])
    }));
}
