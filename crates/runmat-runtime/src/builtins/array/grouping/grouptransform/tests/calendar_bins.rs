use super::*;

#[test]
fn grouptransform_uses_civil_calendar_periods_for_datetime_bins() {
    let dates = block_on(builtin(
        None,
        "datetime",
        vec![tensor(
            &[
                2019., 2020., 2019., 2022., 2020., 2020., // year
                12., 1., 1., 1., 3., 4., // month
                31., 1., 1., 1., 31., 1., // day
            ],
            6,
            3,
        )],
    ))
    .unwrap();
    let values = tensor(&[3., 20., 7., 14., 11., 13.], 6, 1);
    let method = Value::FunctionHandle("sum".into());
    let source = crate::builtins::table::table_from_columns(
        vec!["Date".into(), "Score".into()],
        vec![dates.value().clone(), values.clone()],
    )
    .unwrap();
    for (unit, sums, rows, boundaries) in [
        (
            "year",
            [10., 44., 10., 14., 44., 44.],
            ["2019", "2020", "2019", "2022", "2020", "2020"],
            ("2019", "2022", 4, 2, "2021"),
        ),
        (
            "quarter",
            [3., 31., 7., 14., 31., 13.],
            [
                "Q4 2019", "Q1 2020", "Q1 2019", "Q1 2022", "Q1 2020", "Q2 2020",
            ],
            ("Q1 2019", "Q1 2022", 13, 8, "Q1 2021"),
        ),
        (
            "month",
            [3., 20., 7., 14., 11., 13.],
            [
                "Dec-2019", "Jan-2020", "Jan-2019", "Jan-2022", "Mar-2020", "Apr-2020",
            ],
            ("Jan-2019", "Jan-2022", 37, 13, "Feb-2020"),
        ),
    ] {
        let controls = || vec![Value::string(unit), method.clone()];
        let out = {
            let _count = crate::output_count::push_output_count(Some(2)).unwrap();
            transform(values.clone(), dates.value().clone(), controls()).unwrap()
        };
        let Value::OutputList(results) = out.value() else {
            panic!("expected data and bins");
        };
        assert_eq!(numeric(&results[0]), sums);
        let Value::Object(labels) = &results[1] else {
            panic!("expected categorical periods");
        };
        assert_eq!(labels.property("Ordinal"), Some(&Value::Bool(true)));
        let categories = categorical_categories(labels).unwrap();
        let (first, last, count, index, empty_bin) = boundaries;
        assert_eq!(categories.len(), count);
        assert_eq!(categories.first().map(String::as_str), Some(first));
        assert_eq!(categories.last().map(String::as_str), Some(last));
        assert_eq!(categories[index], empty_bin);
        assert_eq!(
            crate::builtins::table::categorical_observation_labels(labels).unwrap(),
            rows.map(|label| Some(label.to_owned()))
        );
        let transformed = transform(source.clone(), Value::string("Date"), controls()).unwrap();
        let Value::Object(table) = transformed.value() else {
            panic!("expected table");
        };
        let fields = &table_variables_ref(table).unwrap().unwrap().fields;
        let name = format!("{unit}_Date");
        assert_eq!(
            table_variable_names_from_object(table).unwrap(),
            ["Date", "Score", name.as_str()]
        );
        assert_eq!(fields.get("Date"), Some(dates.value()));
        assert_eq!(fields.get(&name), Some(&results[1]));
    }

    for (unit, sums, rows) in [
        (
            "year",
            [30., 30., 30., 14., 24., 24.],
            ["2019", "2019", "2019", "2021", "2020", "2020"],
        ),
        (
            "quarter",
            [23., 23., 7., 14., 24., 24.],
            [
                "Q4 2019", "Q4 2019", "Q1 2019", "Q4 2021", "Q1 2020", "Q1 2020",
            ],
        ),
        (
            "month",
            [23., 23., 7., 14., 24., 24.],
            [
                "Dec-2019", "Dec-2019", "Jan-2019", "Dec-2021", "Mar-2020", "Mar-2020",
            ],
        ),
    ] {
        let transformed = transform(
            source.clone(),
            Value::string("Date"),
            vec![
                Value::string(unit),
                method.clone(),
                Value::string("IncludedEdge"),
                Value::string("right"),
            ],
        )
        .unwrap();
        let Value::Object(table) = transformed.value() else {
            panic!("expected table");
        };
        let fields = &table_variables_ref(table).unwrap().unwrap().fields;
        assert_eq!(numeric(fields.get("Score").unwrap()), sums);
        let Value::Object(labels) = fields.get(&format!("{unit}_Date")).unwrap() else {
            panic!("expected categorical periods");
        };
        assert_eq!(
            crate::builtins::table::categorical_observation_labels(labels).unwrap(),
            rows.map(|label| Some(label.to_owned()))
        );
    }

    let wide = block_on(builtin(
        None,
        "datetime",
        vec![tensor(
            &[
                1899., 1900., 1900., 1999., 2000., 2000., // year
                12., 1., 1., 12., 1., 1., // month
                31., 1., 2., 31., 1., 2., // day
            ],
            6,
            3,
        )],
    ))
    .unwrap();
    for (unit, edge, sums, labels) in [
        (
            "decade",
            "left",
            [3., 27., 27., 14., 24., 24.],
            [
                "[1890, 1900)",
                "[1900, 1910)",
                "[1990, 2000)",
                "[2000, 2010)",
            ],
        ),
        (
            "decade",
            "right",
            [23., 23., 7., 25., 25., 13.],
            [
                "[1890, 1900]",
                "(1900, 1910]",
                "(1990, 2000]",
                "(2000, 2010]",
            ],
        ),
        (
            "century",
            "left",
            [3., 41., 41., 41., 24., 24.],
            [
                "[1800, 1900)",
                "[1900, 2000)",
                "[1900, 2000)",
                "[2000, 2100)",
            ],
        ),
        (
            "century",
            "right",
            [23., 23., 32., 32., 32., 13.],
            [
                "[1800, 1900]",
                "(1900, 2000]",
                "(1900, 2000]",
                "(2000, 2100]",
            ],
        ),
    ] {
        let _count = crate::output_count::push_output_count(Some(2)).unwrap();
        let output = transform(
            values.clone(),
            wide.value().clone(),
            vec![
                Value::string(unit),
                method.clone(),
                Value::string("IncludedEdge"),
                Value::string(edge),
            ],
        )
        .unwrap();
        let Value::OutputList(results) = output.value() else {
            panic!("expected data and calendar intervals");
        };
        assert_eq!(numeric(&results[0]), sums);
        let Value::Object(bins) = &results[1] else {
            panic!("expected categorical intervals");
        };
        let rows = if edge == "right" {
            [0, 0, 1, 2, 2, 3]
        } else {
            [0, 1, 1, 2, 3, 3]
        };
        assert_eq!(
            crate::builtins::table::categorical_observation_labels(bins).unwrap(),
            rows.map(|index| Some(labels[index].to_owned()))
        );
    }
}
