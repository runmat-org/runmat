use crate::builtins::common::tensor;
use crate::call::FunctionArgumentView;
pub(in crate::builtins::math::reduction) use runmat_builtins::CumulativeOptions as Options;
use runmat_builtins::{CumulativeControl, CumulativeKind, ScanArgument};
use runmat_value::Value;

pub(in crate::builtins::math::reduction) fn parse(
    kind: CumulativeKind,
    args: FunctionArgumentView<'_>,
) -> Result<Options, String> {
    let mut controls = [ScanArgument::Unknown; 4];
    let count = args.len();
    if count > controls.len() {
        return Err("too many cumulative controls".into());
    }
    for (slot, value) in controls.iter_mut().zip(args) {
        *slot = decode(value)?;
    }
    kind.bind_scan(&controls[..count], 1)
        .map(|(_, options)| options)
        .map_err(str::to_owned)
}

fn decode(value: &Value) -> Result<ScanArgument, String> {
    if matches!(value, Value::Num(_) | Value::Int(_))
        || matches!(value,Value::Tensor(t) if tensor::is_scalar_tensor(t))
    {
        return tensor::parse_dimension(value, "cumulative scan").map(ScanArgument::Dimension);
    }
    if matches!(value,Value::Tensor(t) if t.is_empty())
        || matches!(value,Value::LogicalArray(t) if t.data.is_empty())
    {
        return Ok(ScanArgument::Empty);
    }
    let control = match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            CumulativeControl::from_public_option(text.as_str())
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            CumulativeControl::from_public_option(
                array.data()[0]
                    .text_ref()
                    .expect("checked nonmissing scalar string")
                    .as_str(),
            )
        }
        Value::CharArray(array) if array.rows == 1 && array.shape.len() <= 2 => {
            array.validate_layout()?;
            CumulativeControl::from_public_code_units(array.data().iter().map(|unit| unit.raw()))
        }
        _ => return Err("unsupported cumulative control type".into()),
    };
    control
        .map(ScanArgument::Option)
        .ok_or_else(|| "unrecognised option".into())
}
#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_types::{
        CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
    };
    use runmat_value::Tensor;

    const KINDS: [CumulativeKind; 4] = [
        CumulativeKind::Sum,
        CumulativeKind::Product,
        CumulativeKind::Minimum,
        CumulativeKind::Maximum,
    ];

    fn matrix() -> Value {
        Value::Tensor(Tensor::new(vec![3., 1., 2., 4.], vec![2, 2]).unwrap())
    }

    fn compare(kind: CumulativeKind, args: &[Value], literals: &[LiteralValue], valid: bool) {
        let entry = kind.catalog_entry();
        let name = entry.identity.name;
        for count in 0..=3 {
            let expected = valid && count <= if kind.has_indices() { 2 } else { 1 };
            let request = CallRequest {
                arguments: args.iter().map(crate::value_fact::value_fact).collect(),
                literals: LiteralContext::new(literals.to_vec()),
                outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
            };
            let inferred = runmat_builtins::infer_catalog_call(entry, &request);
            let actual = block_on(crate::call_builtin_sequence_async_with_outputs(
                name, args, count,
            ));
            assert_eq!(
                inferred.diagnostics.is_empty(),
                expected,
                "{name} {literals:?} -> {count} {:?}",
                inferred.diagnostics
            );
            assert_eq!(
                actual.is_ok(),
                expected,
                "{name} {literals:?} -> {count} {:?}",
                actual.as_ref().err()
            );
            if expected && count > 0 {
                let results = actual.unwrap();
                assert_eq!(results.value().len(), count);
                assert_eq!(inferred.outputs.len(), count);
                for (output, fact) in results.value().iter().zip(&inferred.outputs) {
                    let observed = crate::value_fact::value_fact(output);
                    assert_eq!(observed.kind, fact.kind, "{name} {literals:?}");
                    assert_eq!(observed.shape, fact.shape, "{name} {literals:?}");
                }
            }
        }
    }

    #[test]
    fn cumulative_forms_match_checker_and_requested_outputs() {
        for kind in KINDS {
            let entry = kind.catalog_entry();
            assert_eq!(entry.descriptor.signatures.len(), 27);
            for form in entry.descriptor.signatures {
                let mut args = vec![matrix()];
                let mut literals = vec![LiteralValue::Unknown];
                let mut slots = Vec::new();
                for param in &form.inputs[1..] {
                    let (value, literal) = match param.name {
                        "placeholder" => (
                            Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
                            LiteralValue::Empty,
                        ),
                        "dim" => (Value::Num(2.), LiteralValue::Number(2.)),
                        "direction" => (
                            Value::from("reverse"),
                            LiteralValue::String("reverse".into()),
                        ),
                        "nanflag" => (
                            Value::from("omitmissing"),
                            LiteralValue::String("omitmissing".into()),
                        ),
                        other => panic!("unknown control {other}"),
                    };
                    slots.push(decode(&value).unwrap());
                    args.push(value);
                    literals.push(literal);
                }
                let (selected, _) = kind.bind_scan(&slots, 1).unwrap();
                assert_eq!(selected.label, form.label);
                compare(kind, &args, &literals, true);
                for index in 1..args.len() {
                    for shape in [vec![0, 1], vec![1, 0], vec![0, 0]] {
                        let mut bad = args.clone();
                        let mut facts = literals.clone();
                        bad[index] = Value::ComplexTensor(
                            runmat_value::ComplexTensor::new(vec![], shape).unwrap(),
                        );
                        facts[index] = LiteralValue::Unknown;
                        compare(kind, &bad, &facts, false);
                    }
                }
                if args.len() > 1 {
                    args[1] = Value::Bool(true);
                    literals[1] = LiteralValue::Bool(true);
                    compare(kind, &args, &literals, false);
                } else {
                    compare(kind, &[], &[], false);
                }
            }
        }
    }

    #[test]
    fn cumulative_invalid_dimensions_and_repeated_controls() {
        for kind in KINDS {
            for n in [-1., 0., 1.5, f64::INFINITY, f64::NAN] {
                compare(
                    kind,
                    &[matrix(), Value::Num(n)],
                    &[LiteralValue::Unknown, LiteralValue::Number(n)],
                    false,
                );
            }
            for (a, b) in [
                ("reverse", "forward"),
                ("omitmissing", "includenan"),
                ("reverse", "bogus"),
            ] {
                compare(
                    kind,
                    &[matrix(), Value::from(a), Value::from(b)],
                    &[
                        LiteralValue::Unknown,
                        LiteralValue::String(a.into()),
                        LiteralValue::String(b.into()),
                    ],
                    false,
                );
            }
            compare(
                kind,
                &[matrix(), Value::Num(1.), Value::Num(2.)],
                &[
                    LiteralValue::Unknown,
                    LiteralValue::Number(1.),
                    LiteralValue::Number(2.),
                ],
                false,
            );
            compare(
                kind,
                &[matrix(), matrix()],
                &[LiteralValue::Unknown, LiteralValue::Unknown],
                false,
            );
        }
    }

    #[test]
    fn cumulative_missing_defaults_match_declared_and_explicit_modes() {
        for kind in KINDS {
            let name = kind.catalog_entry().identity.name;
            for mode in [None, Some("includenan"), Some("omitnan")] {
                let mut args = vec![Value::Tensor(
                    Tensor::new(vec![2., f64::NAN, 3.], vec![1, 3]).unwrap(),
                )];
                if let Some(text) = mode {
                    args.push(Value::from(text))
                }
                let result = block_on(crate::call_builtin_sequence_async_with_outputs(
                    name, &args, 1,
                ))
                .unwrap()
                .try_into_single()
                .unwrap();
                let Value::Tensor(t) = result.value() else {
                    panic!("{name}")
                };
                let data = t.materialize_f64();
                if mode.map_or(kind.has_indices(), |s| s == "omitnan") {
                    let last = match kind {
                        CumulativeKind::Sum => 5.,
                        CumulativeKind::Product => 6.,
                        CumulativeKind::Minimum => 2.,
                        CumulativeKind::Maximum => 3.,
                    };
                    assert_eq!(data, vec![2., 2., last], "{name} {mode:?}");
                } else {
                    assert_eq!(data[0], 2.);
                    assert!(
                        data[1].is_nan() && data[2].is_nan(),
                        "{name} {mode:?} {data:?}"
                    );
                }
            }
        }
    }
}
