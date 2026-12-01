use runmat_value::{IntegerStorage, StringArray, Tensor, Value};

use crate::builtins::common::binary::BinaryInputPlan;

mod alignment;
mod ownership;
mod unary;

fn table(names: &[&str], columns: &[&[f64]]) -> Value {
    super::super::table_from_columns(
        names.iter().map(|name| (*name).to_string()).collect(),
        columns
            .iter()
            .map(|values| {
                Value::Tensor(Tensor::new(values.to_vec(), vec![values.len(), 1]).unwrap())
            })
            .collect(),
    )
    .unwrap()
}

fn set_row_names(value: &mut Value, names: &[&str]) {
    let Value::Object(object) = value else {
        panic!("expected table")
    };
    let mut properties = super::super::table_public_properties(object).unwrap();
    crate::builtins::common::test_support::replace_struct_field_unbounded(
        &mut properties,
        super::super::ROW_NAMES,
        Value::StringArray(
            StringArray::new(
                names.iter().map(|name| (*name).to_string()).collect(),
                vec![names.len(), 1],
            )
            .unwrap(),
        ),
    );
    super::super::sync_table_properties(None, object, properties).unwrap();
}

fn timetable(values: &[f64], row_times: Vec<u64>) -> Value {
    let mut value = table(&["A"], &[values]);
    let Value::Object(object) = &mut value else {
        panic!("expected table")
    };
    *object = crate::builtins::common::test_support::reclassify_object_unbounded(
        object,
        super::super::TIMETABLE_CLASS.display_name(),
    );
    let times = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(row_times), vec![values.len(), 1]).unwrap(),
    );
    super::super::set_timetable_row_times(None, object, Some(times), None).unwrap();
    value
}
