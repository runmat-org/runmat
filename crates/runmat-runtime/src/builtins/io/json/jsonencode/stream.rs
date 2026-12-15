//! Streaming structure-file JSON for `writestruct`.
//!
//! The text matches `encode_structure_file` byte for byte. Structures,
//! structure arrays and real numeric or logical arrays are written element by
//! element, and the text goes to the sink each time the buffer holds
//! [`FLUSH_BYTES`], so the document is never built whole. Other leaves (text,
//! cells, complex and sparse values) are converted one leaf at a time.

use super::convert::{compute_strides, tensor_value_to_json};
use super::render::{escape_json_string, JsonWriter};
use super::*;
use runmat_value::StructArray;

const FLUSH_BYTES: usize = 64 * 1024;

/// Receives structure-file text as the encoder's buffer fills.
pub(in crate::builtins::io) trait StructureFileSink {
    async fn write_text(&mut self, text: &str) -> BuiltinResult<()>;
}

/// Write `value` as a structure file (`writestruct` JSON) to `sink`.
pub(in crate::builtins::io) async fn stream_structure_file<S: StructureFileSink>(
    value: &Value,
    pretty_print: bool,
    convert_inf_and_nan: bool,
    sink: &mut S,
) -> BuiltinResult<()> {
    let mut writer = JsonWriter::new(pretty_print);
    writer.whole_float_point = true;
    let mut streamer = Streamer {
        writer,
        options: JsonEncodeOptions {
            pretty_print,
            convert_inf_and_nan,
            struct_array_layout: StructArrayLayout::StructureFile,
            active_maps: Vec::new(),
        },
        sink,
    };
    streamer.value(value).await?;
    let rest = std::mem::take(&mut streamer.writer.output);
    if !rest.is_empty() {
        streamer.sink.write_text(&rest).await?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Elements<'v> {
    Structs(&'v StructArray),
    Numbers(&'v Tensor),
    Logicals(&'v LogicalArray),
}

struct Streamer<'s, S> {
    writer: JsonWriter,
    options: JsonEncodeOptions,
    sink: &'s mut S,
}

impl<S: StructureFileSink> Streamer<'_, S> {
    async fn flush_full(&mut self) -> BuiltinResult<()> {
        if self.writer.output.len() >= FLUSH_BYTES {
            self.sink.write_text(&self.writer.output).await?;
            self.writer.output.clear();
        }
        Ok(())
    }

    #[async_recursion::async_recursion(?Send)]
    async fn value(&mut self, value: &Value) -> BuiltinResult<()> {
        match value {
            Value::Struct(st) => self.object(st.fields.iter()).await,
            Value::StructArray(array) => {
                if array.is_empty() {
                    self.writer.output.push_str("[]");
                    return Ok(());
                }
                let shape = array.shape();
                let rank = shape
                    .iter()
                    .rposition(|&extent| extent != 1)
                    .map_or(0, |axis| axis + 1);
                let keep: Vec<usize> = if rank <= 2 {
                    // A struct scalar is an object; a row or column vector is
                    // one list.
                    (0..shape.len()).filter(|&axis| shape[axis] != 1).collect()
                } else {
                    // Keep the interior singleton axes of real N-D arrays.
                    (0..rank).collect()
                };
                self.strided(shape, &keep, Elements::Structs(array)).await
            }
            Value::Tensor(tensor) => {
                if tensor::tensor_element_len(tensor) == 0 {
                    self.writer.output.push_str("[]");
                    return Ok(());
                }
                let keep = singleton_free(tensor.shape());
                self.strided(tensor.shape(), &keep, Elements::Numbers(tensor))
                    .await
            }
            Value::LogicalArray(logical) => {
                if logical.shape.is_empty() || logical.data.is_empty() {
                    self.writer.output.push_str("[]");
                    return Ok(());
                }
                let keep = singleton_free(&logical.shape);
                self.strided(&logical.shape, &keep, Elements::Logicals(logical))
                    .await
            }
            other => {
                let json = value_to_json(other, &self.options)?;
                self.writer.write_value(&json);
                self.flush_full().await
            }
        }
    }

    async fn object<'f>(
        &mut self,
        fields: impl Iterator<Item = (&'f str, &'f Value)>,
    ) -> BuiltinResult<()> {
        let mut fields: Vec<(&str, &Value)> = fields.collect();
        // Field order matches the encoder's sorted map.
        fields.sort_by(|left, right| left.0.cmp(right.0));
        if fields.is_empty() {
            self.writer.output.push_str("{}");
            return Ok(());
        }
        let pretty = self.writer.pretty;
        self.writer.output.push('{');
        if pretty {
            self.writer.output.push('\n');
            self.writer.indent += 1;
        }
        let count = fields.len();
        for (index, (key, value)) in fields.into_iter().enumerate() {
            self.writer.write_indent();
            self.writer.output.push('"');
            self.writer.output.push_str(&escape_json_string(key));
            self.writer.output.push('"');
            self.writer.output.push_str(if pretty { ": " } else { ":" });
            self.value(value).await?;
            if index + 1 < count {
                self.writer
                    .output
                    .push_str(if pretty { ",\n" } else { "," });
            }
            self.flush_full().await?;
        }
        self.close('}');
        Ok(())
    }

    fn close(&mut self, bracket: char) {
        if self.writer.pretty {
            self.writer.output.push('\n');
            self.writer.indent = self.writer.indent.saturating_sub(1);
            self.writer.write_indent();
        }
        self.writer.output.push(bracket);
    }

    /// Nested lists over the kept axes, as the encoder's strided arrays.
    async fn strided(
        &mut self,
        shape: &[usize],
        keep: &[usize],
        elements: Elements<'_>,
    ) -> BuiltinResult<()> {
        if keep.is_empty() {
            return self.element(elements, 0).await;
        }
        if keep.iter().any(|&axis| shape.get(axis).copied() == Some(0)) {
            self.writer.output.push_str("[]");
            return Ok(());
        }
        let strides = compute_strides(shape)?;
        let dims: Vec<usize> = keep.iter().map(|&axis| shape[axis]).collect();
        let steps: Vec<usize> = keep.iter().map(|&axis| strides[axis]).collect();
        self.level(&dims, &steps, 0, 0, elements).await
    }

    fn level<'a>(
        &'a mut self,
        dims: &'a [usize],
        steps: &'a [usize],
        level: usize,
        base: usize,
        elements: Elements<'a>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = BuiltinResult<()>> + 'a>> {
        Box::pin(async move {
            let size = dims[level];
            let innermost = level + 1 == dims.len();
            // Pretty output keeps a list of scalars on one line.
            let inline =
                !self.writer.pretty || (innermost && !matches!(elements, Elements::Structs(_)));
            self.writer.output.push('[');
            if !inline {
                self.writer.output.push('\n');
                self.writer.indent += 1;
            }
            for index in 0..size {
                let offset = index
                    .checked_mul(steps[level])
                    .and_then(|component| base.checked_add(component))
                    .ok_or_else(|| {
                        jsonencode_error_with(
                            &JSONENCODE_ERROR_INTERNAL,
                            "jsonencode: array offset exceeds platform limits",
                        )
                    })?;
                if !inline {
                    self.writer.write_indent();
                }
                if innermost {
                    self.element(elements, offset).await?;
                } else {
                    self.level(dims, steps, level + 1, offset, elements).await?;
                }
                if index + 1 < size {
                    self.writer
                        .output
                        .push_str(if inline { "," } else { ",\n" });
                }
                self.flush_full().await?;
            }
            if inline {
                self.writer.output.push(']');
            } else {
                self.close(']');
            }
            Ok(())
        })
    }

    async fn element(&mut self, elements: Elements<'_>, offset: usize) -> BuiltinResult<()> {
        match elements {
            Elements::Structs(array) => {
                let element = array.get_linear(offset).ok_or_else(|| {
                    jsonencode_error_with(
                        &JSONENCODE_ERROR_INTERNAL,
                        "jsonencode: structure-array offset is out of bounds",
                    )
                })?;
                self.object(element.fields.iter()).await
            }
            Elements::Numbers(tensor) => {
                let json = tensor_value_to_json(tensor, offset, &self.options)?;
                self.writer.write_value(&json);
                Ok(())
            }
            Elements::Logicals(logical) => {
                let flag = logical.data.get(offset).copied().unwrap_or(0) != 0;
                self.writer
                    .output
                    .push_str(if flag { "true" } else { "false" });
                Ok(())
            }
        }
    }
}

fn singleton_free(shape: &[usize]) -> Vec<usize> {
    (0..shape.len()).filter(|&axis| shape[axis] != 1).collect()
}

#[cfg(test)]
mod tests {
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
        futures::executor::block_on(stream_structure_file(value, pretty, convert, &mut sink))
            .unwrap();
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
        let cell = Value::Cell(
            CellArray::new(vec![Value::Num(1.0), Value::string("x\"y")], 1, 2).unwrap(),
        );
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
}
