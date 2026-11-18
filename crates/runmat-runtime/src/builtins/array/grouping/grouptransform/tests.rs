use super::*;
use futures::executor::block_on;
use runmat_value::Tensor;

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
