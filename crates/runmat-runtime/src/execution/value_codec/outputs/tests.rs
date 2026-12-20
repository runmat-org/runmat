use super::*;
use runmat_value::CellArray;

#[test]
fn original_output_ordinals_and_cell_shape_survive_transport() {
    let cell = Value::Cell(CellArray::new(vec![Value::Num(7.0), Value::Num(9.0)], 1, 2).unwrap());
    for (value, count) in [
        (Value::output_list(vec![]), 0),
        (cell.clone(), 1),
        (Value::output_list(vec![cell.clone(), Value::Num(11.0)]), 2),
    ] {
        let payloads = encode_inline_outputs(&value, count).unwrap();
        assert_eq!(decode_inline_outputs(&payloads, count).unwrap(), value);
        assert!(decode_inline_outputs(&payloads, count + 1).is_err());
    }
    assert!(encode_inline_outputs(&cell, 2).is_err());
    assert!(encode_inline_outputs(&Value::output_list(vec![cell]), 2).is_err());
}
