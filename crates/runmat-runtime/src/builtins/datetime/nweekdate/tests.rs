use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use futures::executor::block_on;

#[test]
fn requested_occurrence_and_companion_week_match_reference_examples() {
    let run = |inputs| block_on(nweekdate_builtin(None, builtin_arguments(inputs))).unwrap();
    let options = |occurrence, companion| {
        vec![
            Value::Num(occurrence),
            Value::Num(6.0),
            Value::Num(2021.0),
            Value::Num(6.0),
            Value::Num(companion),
        ]
    };
    assert_eq!(run(options(1.0, 0.0)), Value::Num(738311.0));
    assert_eq!(run(options(1.0, 2.0)), Value::Num(738318.0));
    assert_eq!(run(options(5.0, 0.0)), Value::Num(0.0));
    assert_eq!(run(options(1.0, 0.0)[..4].to_vec()), Value::Num(738311.0));
    let mut datetime = options(1.0, 2.0);
    datetime.push(Value::from("datetime"));
    let result = run(datetime);
    let serials = super::super::serials_from_datetime_value(&result).unwrap();
    assert_eq!(serials.materialize_f64(), [738318.0]);

    let mut absent = options(5.0, 0.0);
    absent.push(Value::CharArray(runmat_value::CharArray::new_row(
        "datetime",
    )));
    let serials = super::super::serials_from_datetime_value(&run(absent)).unwrap();
    let date = super::super::naive_from_datenum(serials.materialize_f64()[0]).unwrap();
    assert_eq!((date.year(), date.month(), date.day()), (0, 12, 31));
}

#[test]
fn vector_expansion_preserves_the_first_vector_orientation() {
    let years = Value::Tensor(Tensor::new(vec![2019.0, 2020.0, 2021.0], vec![3, 1]).unwrap());
    let values = vec![Value::Num(1.0), Value::Num(2.0), years, Value::Num(5.0)];
    let Value::Tensor(result) =
        block_on(nweekdate_builtin(None, builtin_arguments(values))).unwrap()
    else {
        panic!("vector output");
    };
    assert_eq!(result.shape(), &[3, 1]);
    let dates: Vec<_> = result
        .materialize_f64()
        .into_iter()
        .map(|serial| super::super::naive_from_datenum(serial).unwrap().day())
        .collect();
    assert_eq!(dates, [6, 4, 3]);
}
