use super::*;
use crate::builtins::table::{
    categorical_categories, table_variable_names_from_object, table_variables_ref,
};
use futures::executor::block_on;
use runmat_value::{IntegerStorage, LogicalArray, StringArray, Tensor};

fn tensor(data: &[f64], rows: usize, cols: usize) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![rows, cols]).unwrap())
}

fn transform(data: Value, groups: Value, rest: Vec<Value>) -> BuiltinResult<RootedValue> {
    block_on(grouptransform_builtin(
        None,
        data,
        groups,
        RootedValues::new(rest).unwrap().into(),
    ))
}

fn numeric(value: &Value) -> Vec<f64> {
    match value {
        Value::Tensor(value) => value.materialize_f64(),
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn grouptransform_scatter_preserves_source_rows_and_broadcasts_callback() {
    let data = tensor(&[3., 10., 7., 14., 2., 1., 6., 5.], 4, 2);
    let groups = tensor(&[1., 2., 1., 2.], 4, 1);
    let centered = transform(
        data.clone(),
        groups.clone(),
        vec![Value::string("meancenter")],
    )
    .unwrap();
    assert_eq!(
        numeric(centered.value()),
        [-2., -2., 2., 2., -2., -2., 2., 2.]
    );
    let output = transform(
        data,
        groups,
        vec![
            Value::FunctionHandle("sum".into()),
            Value::string("ReplaceValues"),
            Value::Bool(false),
        ],
    )
    .unwrap();
    assert_eq!(
        numeric(output.value()),
        [3., 10., 7., 14., 2., 1., 6., 5., 10., 24., 10., 24., 8., 6., 8., 6.]
    );
}

#[test]
fn grouptransform_keeps_each_grouping_column_when_there_is_one_observation() {
    let data = tensor(&[3., 4.], 1, 2);
    let method = Value::FunctionHandle("sum".into());
    let _count = crate::output_count::push_output_count(Some(2)).unwrap();
    let numeric = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![9_007_199_254_740_992, 9_007_199_254_740_993]),
            vec![1, 2],
        )
        .unwrap(),
    );
    let logical = Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap());
    let text =
        Value::StringArray(StringArray::new(vec!["b".into(), "a".into()], vec![1, 2]).unwrap());
    for groups in [numeric, logical, text] {
        let out = transform(data.clone(), groups.clone(), vec![method.clone()]).unwrap();
        let Value::OutputList(results) = out.value() else {
            panic!("expected transformed data and grouping columns");
        };
        assert_eq!(results[0], data);
        let Value::Cell(labels) = &results[1] else {
            panic!("expected one cell per grouping column");
        };
        assert_eq!(labels.data().len(), 2);
        for (column, label) in labels.data().iter().enumerate() {
            let expected = super::super::splitapply::select_columns(&groups, &[column]).unwrap();
            assert_eq!(*label, expected);
        }
    }

    // A paged grouping array must not discard its later pages. A row
    // vector also cannot supply one group key per observation of a column.
    let paged = Value::Tensor(Tensor::new(vec![1., 2., 3., 4.], vec![1, 2, 2]).unwrap());
    assert!(transform(data, paged, vec![method.clone()]).is_err());
    assert!(transform(
        tensor(&[3., 4.], 2, 1),
        tensor(&[1., 2.], 1, 2),
        vec![method],
    )
    .is_err());
}

#[test]
fn grouptransform_aligns_bins_and_keeps_tabular_columns() {
    let data = tensor(&[3., 1., 4., 2.], 4, 1);
    let groups = tensor(&[1., 2., 3., 4.], 4, 1);
    let out = {
        let _count = crate::output_count::push_output_count(Some(2)).unwrap();
        transform(
            data.clone(),
            groups,
            vec![tensor(&[1., 3., 5.], 1, 3), Value::string("meancenter")],
        )
        .unwrap()
    };
    let Value::OutputList(values) = out.value() else {
        panic!("expected data and group labels");
    };
    assert_eq!(numeric(&values[0]), [1., -1., 1., -1.]);
    let Value::StringArray(labels) = &values[1] else {
        panic!("expected bin labels");
    };
    assert_eq!(labels.data()[0], labels.data()[1]);
    assert_ne!(labels.data()[0], labels.data()[2]);

    let table = crate::builtins::table::table_from_columns(
        vec!["g".into(), "v".into()],
        vec![tensor(&[1., 2., 1., 2.], 4, 1), data],
    )
    .unwrap();
    let table = transform(
        table,
        Value::string("g"),
        vec![
            Value::string("meancenter"),
            Value::string("v"),
            Value::string("ReplaceValues"),
            Value::Bool(false),
        ],
    )
    .unwrap();
    let Value::Object(table) = table.value() else {
        panic!("expected table");
    };
    let fields = table_variables_ref(table).unwrap().unwrap();
    assert_eq!(
        table_variable_names_from_object(table).unwrap(),
        ["g", "v", "meancenter_v"]
    );
    assert_eq!(numeric(fields.fields.get("v").unwrap()), [3., 1., 4., 2.]);
    assert_eq!(
        numeric(fields.fields.get("meancenter_v").unwrap()),
        [-0.5, -0.5, 0.5, 0.5]
    );

    let dates = block_on(builtin(
        None,
        "datetime",
        vec![tensor(
            &[2017., 2017., 2017., 2017., 3., 3., 4., 3., 4., 7., 1., 11.],
            4,
            3,
        )],
    ))
    .unwrap();
    let data = tensor(&[3., 1., 4., 2.], 4, 1);
    let scheme = Value::Cell(
        CellArray::new(
            vec![Value::string("dayname"), Value::string("monthname")],
            1,
            2,
        )
        .unwrap(),
    );
    let source = crate::builtins::table::table_from_columns(
        vec!["Date".into(), "Profit".into()],
        vec![dates.value().clone(), data],
    )
    .unwrap();
    let table = transform(
        source,
        Value::string("Date"),
        vec![scheme, Value::string("meancenter")],
    )
    .unwrap();
    let Value::Object(table) = table.value() else {
        panic!("expected binned table")
    };
    let fields = table_variables_ref(table).unwrap().unwrap();
    assert_eq!(
        table_variable_names_from_object(table).unwrap(),
        ["Date", "Profit", "dayname_Date", "monthname_Date"],
    );
    assert_eq!(fields.fields.get("Date").unwrap(), dates.value());
    assert_eq!(
        numeric(fields.fields.get("Profit").unwrap()),
        [0.5, 0., 0., -0.5]
    );
    let labels = |name: &str| {
        let Value::Object(value) = fields.fields.get(name).unwrap() else {
            panic!("expected categorical bin labels")
        };
        crate::builtins::table::categorical_observation_labels(value).unwrap()
    };
    assert_eq!(
        labels("dayname_Date"),
        ["Saturday", "Tuesday", "Saturday", "Saturday"].map(|s| Some(s.to_owned()))
    );
    assert_eq!(
        labels("monthname_Date"),
        ["March", "March", "April", "March"].map(|s| Some(s.to_owned()))
    );
}

#[test]
fn grouptransform_appends_ordinal_numeric_bins_to_tables() {
    let groups = tensor(&[2., 3., 1., 5.], 4, 1);
    let source = crate::builtins::table::table_from_columns(
        vec!["Age".into(), "Score".into()],
        vec![groups.clone(), tensor(&[3., 10., 7., 14.], 4, 1)],
    )
    .unwrap();
    let edges = tensor(&[1., 3., 6., 7.], 1, 4);
    for (scheme, side, scores, categories) in [
        (
            edges.clone(),
            "left",
            [10., 24., 10., 24.],
            &["[1, 3)", "[3, 6)", "[6, 7]"][..],
        ),
        (
            edges,
            "right",
            [20., 20., 20., 14.],
            &["[1, 3]", "(3, 6]", "(6, 7]"][..],
        ),
        (
            Value::Num(2.),
            "right",
            [20., 20., 20., 14.],
            &["[1, 3]", "(3, 5]"][..],
        ),
    ] {
        let out = transform(
            source.clone(),
            Value::string("Age"),
            vec![
                scheme,
                Value::FunctionHandle("sum".into()),
                Value::string("IncludedEdge"),
                Value::string(side),
            ],
        )
        .unwrap();
        let Value::Object(table) = out.value() else {
            panic!("expected table");
        };
        let fields = &table_variables_ref(table).unwrap().unwrap().fields;
        assert_eq!(
            table_variable_names_from_object(table).unwrap(),
            ["Age", "Score", "disc_Age"]
        );
        assert_eq!(fields.get("Age").unwrap(), &groups);
        assert_eq!(numeric(fields.get("Score").unwrap()), scores);
        let Value::Object(labels) = fields.get("disc_Age").unwrap() else {
            panic!("expected categorical bin column");
        };
        assert_eq!(labels.property("Ordinal"), Some(&Value::Bool(true)));
        assert_eq!(categorical_categories(labels).unwrap(), categories);
        let expected = if side == "left" {
            [0, 1, 0, 1]
        } else {
            [0, 0, 0, 1]
        };
        assert_eq!(
            crate::builtins::table::categorical_observation_labels(labels).unwrap(),
            expected.map(|index| Some(categories[index].to_string()))
        );
    }
}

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
}
