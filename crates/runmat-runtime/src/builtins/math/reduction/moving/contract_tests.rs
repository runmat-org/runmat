use super::keywords::keyword;
use futures::executor::block_on;
use runmat_builtins::{builtin_catalog_entry_by_name, MovingControls, MovingToken};
use runmat_types::{
    CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
};
use runmat_value::{Tensor, Value};

const NAMES: [&str; 8] = [
    "movmean",
    "movsum",
    "movprod",
    "movmin",
    "movmax",
    "movmedian",
    "movstd",
    "movvar",
];

fn check(name: &'static str, args: &[Value], literals: &[LiteralValue], valid: bool) {
    let entry = builtin_catalog_entry_by_name(name).unwrap();
    for count in 0..=2 {
        let request = CallRequest {
            arguments: args.iter().map(crate::value_fact::value_fact).collect(),
            literals: LiteralContext::new(literals.to_vec()),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
        };
        let inferred = runmat_builtins::infer_catalog_call(entry, &request);
        let actual = block_on(crate::call_builtin_sequence_async_with_outputs(
            name, args, count,
        ));
        let expected = valid && count <= 1;
        assert_eq!(
            inferred.diagnostics.is_empty(),
            expected,
            "{name} {literals:?} {count} {:?}",
            inferred.diagnostics
        );
        assert_eq!(
            actual.is_ok(),
            expected,
            "{name} {literals:?} {count} {:?}",
            actual.as_ref().err()
        );
        if expected && count == 1 {
            let results = actual.unwrap();
            assert_eq!(results.value().len(), 1);
            let output = crate::value_fact::value_fact(results.value().iter().next().unwrap());
            assert_eq!(output.kind, inferred.outputs[0].kind, "{name} {literals:?}");
            assert_eq!(
                output.shape, inferred.outputs[0].shape,
                "{name} {literals:?}"
            );
        }
    }
}

fn data() -> Value {
    Value::Tensor(Tensor::new(vec![1., 2., 3., 4., 5., 6., 7., 8.], vec![2, 4]).unwrap())
}

#[test]
fn moving_signatures_select_one_form_and_agree_with_dispatch() {
    use LiteralValue::{Number, String, Unknown};
    for name in NAMES {
        let descriptor = builtin_catalog_entry_by_name(name).unwrap().descriptor;
        assert_eq!(
            descriptor.signatures.len(),
            if matches!(name, "movstd" | "movvar") {
                12
            } else {
                8
            }
        );
        for signature in descriptor.signatures {
            let mut args = vec![data(), Value::Num(2.)];
            let mut literals = vec![Unknown, Number(2.)];
            for param in &signature.inputs[2..] {
                let (value, literal) = match param.name {
                    "w" => (Value::Num(0.), Number(0.)),
                    "dim" => (Value::Num(2.), Number(2.)),
                    "nanflag" => (Value::from("omitmissing"), String("omitmissing".into())),
                    "NameValue" => {
                        args.push(Value::from("Endpoints"));
                        literals.push(String("Endpoints".into()));
                        (Value::from("discard"), String("discard".into()))
                    }
                    other => panic!("unknown argument {other}"),
                };
                args.push(value);
                literals.push(literal);
            }
            let (selected, _) = MovingControls::bind(descriptor, args.len() - 2, |i| {
                keyword(&args[i + 2]).map_or(MovingToken::Numeric, MovingToken::Text)
            })
            .unwrap()
            .unwrap();
            assert_eq!(selected.label, signature.label);
            check(name, &args, &literals, true);
            args[1] = Value::Num(0.);
            literals[1] = Number(0.);
            check(name, &args, &literals, false);
        }
    }
}

#[test]
fn moving_options_and_irregular_samples_follow_the_same_rules() {
    use LiteralValue::{Number, String, Unknown, Vector};
    for name in NAMES {
        for options in [
            &["Endpoints"][..],
            &["SamplePoints"],
            &["Endpoints", "other"],
            &["omitnan", "includenan"],
            &["Endpoints", "shrink", "Endpoints", "fill"],
            &["other"],
        ] {
            let mut args = vec![data(), Value::Num(2.)];
            let mut literals = vec![Unknown, Number(2.)];
            for &option in options {
                args.push(Value::from(option));
                literals.push(String(option.into()));
            }
            check(name, &args, &literals, false);
        }
        for (samples, endpoint, valid) in [
            (vec![0., 2.], "shrink", true),
            (vec![0., 2.], "discard", false),
            (vec![1., 1.], "shrink", false),
            (vec![1., 2., 3.], "shrink", false),
        ] {
            let points = Tensor::new(samples.clone(), vec![1, samples.len()]).unwrap();
            check(
                name,
                &[
                    data(),
                    Value::Num(2.5),
                    Value::from("SamplePoints"),
                    Value::Tensor(points),
                    Value::from("Endpoints"),
                    Value::from(endpoint),
                ],
                &[
                    Unknown,
                    Number(2.5),
                    String("SamplePoints".into()),
                    Vector(samples.into_iter().map(Number).collect()),
                    String("Endpoints".into()),
                    String(endpoint.into()),
                ],
                valid,
            );
        }
    }
}
