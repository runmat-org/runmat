use super::*;
use runmat_value::IntValue;

#[test]
fn port_ranges_validate() {
    assert_eq!(
        parse_ports(&Value::Num(0.0)),
        Some(ListenerPorts::EPHEMERAL)
    );
    assert_eq!(
        parse_ports(&Value::Int(IntValue::U16(0))),
        Some(ListenerPorts::EPHEMERAL)
    );
    let row = Value::Tensor(Tensor::new_2d(vec![21000.0, 22000.0], 1, 2).unwrap());
    let column = Value::Tensor(Tensor::new_2d(vec![21000.0, 22000.0], 2, 1).unwrap());
    for value in [row, column] {
        assert_eq!(
            parse_ports(&value).unwrap().inclusive_bounds(),
            Some((21000, 22000))
        );
    }
    for value in [
        Value::Num(1.0),
        Value::Num(f64::NAN),
        Value::Tensor(Tensor::new_2d(vec![22000.0, 21000.0], 1, 2).unwrap()),
        Value::Tensor(Tensor::new_2d(vec![0.0, 10.0], 1, 2).unwrap()),
        Value::Tensor(Tensor::new_2d(vec![1.5, 10.0], 1, 2).unwrap()),
        Value::Tensor(Tensor::new_2d(vec![1.0, 70000.0], 1, 2).unwrap()),
        Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 3.0], 1, 3).unwrap()),
        Value::from("27370"),
    ] {
        assert!(parse_ports(&value).is_none(), "{value:?}");
    }
}
