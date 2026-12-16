use super::*;
use runmat_value::{CellArray, StructArray, StructValue};

struct Collect {
    text: String,
    writes: usize,
}

impl StructureFileSink for Collect {
    async fn write_text(&mut self, text: &str) -> BuiltinResult<()> {
        self.text.push_str(text);
        self.writes += 1;
        Ok(())
    }
}

fn streamed(value: &Value, pretty: bool, convert: bool) -> (String, usize) {
    let mut sink = Collect {
        text: String::new(),
        writes: 0,
    };
    futures::executor::block_on(stream_structure_file(value, pretty, convert, &mut sink)).unwrap();
    (sink.text, sink.writes)
}

fn record(name: &str, values: Value) -> StructValue {
    StructValue::from_fields_unbounded([
        ("Name".into(), Value::string(name)),
        ("Values".into(), values),
        ("Flag".into(), Value::Bool(true)),
        ("Empty".into(), Value::Tensor(Tensor::zeros(vec![0, 0]))),
    ])
}

/// The streamed text equals the whole-document encoder for every layout
/// the streamer walks itself and for the leaves it hands to the encoder.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn streamed_structure_file_matches_whole_document() {
    let matrix = Tensor::new(
        vec![1.0, 2.0, 3.5, f64::NAN, 5.0, f64::INFINITY],
        vec![2, 3],
    )
    .unwrap();
    let cube = Tensor::new((0..12).map(f64::from).collect(), vec![2, 1, 3, 2]).unwrap();
    let logical = LogicalArray::new(vec![1, 0, 1, 1], vec![2, 2]).unwrap();
    let row = Value::StructArray(
        StructArray::new(
            vec![
                record("a", Value::Num(1.0)),
                record("b", Value::Tensor(matrix.clone())),
            ],
            vec![1, 2],
        )
        .unwrap(),
    );
    let grid = Value::StructArray(
        StructArray::new(
            (0..4)
                .map(|i| record(&format!("g{i}"), Value::Num(i as f64)))
                .collect(),
            vec![2, 2],
        )
        .unwrap(),
    );
    let deep = Value::StructArray(
        StructArray::new(
            (0..2)
                .map(|i| record(&format!("d{i}"), Value::Num(i as f64)))
                .collect(),
            vec![1, 1, 2],
        )
        .unwrap(),
    );
    let empty_array = Value::StructArray(StructArray::new(Vec::new(), vec![0, 0]).unwrap());
    let cell =
        Value::Cell(CellArray::new(vec![Value::Num(1.0), Value::string("x\"y")], 1, 2).unwrap());
    let top = Value::Struct(StructValue::from_fields_unbounded([
        ("zeta".into(), Value::Tensor(matrix)),
        ("alpha".into(), row),
        ("grid".into(), grid),
        ("deep".into(), deep),
        ("emptyArray".into(), empty_array),
        ("cube".into(), Value::Tensor(cube)),
        ("mask".into(), Value::LogicalArray(logical)),
        ("cell".into(), cell),
        ("int".into(), Value::Int(runmat_value::IntValue::I32(-7))),
        ("empty".into(), Value::Struct(StructValue::new())),
        ("text".into(), Value::string("tab\there")),
    ]));
    for pretty in [true, false] {
        for convert in [true, false] {
            let whole = encode_structure_file(&top, pretty, convert).unwrap();
            assert_eq!(
                streamed(&top, pretty, convert).0,
                whole,
                "pretty={pretty} convert={convert}"
            );
        }
    }
}

/// Large documents reach the sink in bounded pieces.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn large_structure_file_streams_in_bounded_pieces() {
    let values = Tensor::new(
        (0..60_000).map(|i| i as f64 + 0.5).collect(),
        vec![1, 60_000],
    )
    .unwrap();
    let records: Vec<StructValue> = (0..2_000)
        .map(|i| record(&format!("r{i}"), Value::Num(i as f64)))
        .collect();
    let top = Value::Struct(StructValue::from_fields_unbounded([
        ("values".into(), Value::Tensor(values)),
        (
            "records".into(),
            Value::StructArray(StructArray::new(records, vec![2_000, 1]).unwrap()),
        ),
    ]));
    let (text, writes) = streamed(&top, true, true);
    assert_eq!(text, encode_structure_file(&top, true, true).unwrap());
    assert!(writes > 4, "{} bytes in {writes} writes", text.len());
}
