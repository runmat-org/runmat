//! Publish an initialized legacy network only after both Caffe inputs agree.

use std::collections::BTreeMap;

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::Value;

use crate::{
    builtins::deep_learning::{layer_object, scalar_text},
    call::FunctionArgumentView,
    context::RuntimeContext,
    execution::RootedValue,
    BuiltinResult,
};

use super::{
    admit_invocation, admit_parse, cancellation, checkpoint, deploy, filename, invalid, layers,
    read_file, text, unsupported, TEXT_SCRATCH_PER_BYTE, WEIGHT_SCRATCH_PER_BYTE,
};

const FUNCTION: &str = "importCaffeNetwork";
const OUTPUT_NAME: &str = "ClassificationOutput";
const MAX_CLASSES: usize = 4_096;

#[derive(Default)]
struct Options<'a> {
    input_size: Option<layers::InputSize>,
    mean: Option<&'a Value>,
    classes: Option<&'a Value>,
}

fn options(args: FunctionArgumentView<'_>) -> BuiltinResult<Options<'_>> {
    let Some(names) =
        runmat_builtins::IMPORT_CAFFE_NETWORK_DESCRIPTOR.option_offsets(2, args.len())
    else {
        return Err(invalid(
            FUNCTION,
            "network options must be name-value pairs",
        ));
    };
    let mut parsed = Options::default();
    for index in names {
        let key = scalar_text(args.get(index).expect("option"), FUNCTION)?;
        let value = args.get(index + 1).expect("paired option value");
        let duplicate = match key.to_ascii_lowercase().as_str() {
            "inputsize" => parsed
                .input_size
                .replace(layers::InputSize::supplied(value, FUNCTION)?)
                .is_some(),
            "averageimage" => parsed.mean.replace(value).is_some(),
            "classes" => parsed.classes.replace(value).is_some(),
            _ => {
                return Err(unsupported(
                    FUNCTION,
                    format!("unsupported network option '{key}'"),
                ))
            }
        };
        if duplicate {
            return Err(invalid(FUNCTION, format!("duplicate option '{key}'")));
        }
    }
    Ok(parsed)
}

fn average_image(
    value: Option<&Value>,
    [height, width, channels]: [usize; 3],
) -> BuiltinResult<Option<Value>> {
    let Some(value) = value else { return Ok(None) };
    let shape = match value {
        Value::Tensor(tensor) => tensor.shape(),
        Value::Num(_) | Value::Int(_) => &[1, 1],
        _ => return Err(invalid(FUNCTION, "AverageImage must be a real host image")),
    };
    if shape != [height, width, channels] && !(channels == 1 && shape == [height, width]) {
        return Err(invalid(
            FUNCTION,
            "AverageImage must match the complete input image shape",
        ));
    }
    let finite = |number: f64| (number as f32).is_finite();
    let all_finite = match value {
        Value::Tensor(tensor) => (0..tensor.len()).all(|index| {
            tensor
                .numeric_value_at(index)
                .is_some_and(|number| finite(number.materialize_f64()))
        }),
        Value::Num(number) => finite(*number),
        Value::Int(_) => true,
        _ => unreachable!("admitted host numerical image"),
    };
    if !all_finite {
        return Err(invalid(
            FUNCTION,
            "AverageImage must contain finite values at single precision",
        ));
    }
    Ok(Some(value.clone()))
}

pub(in crate::builtins::deep_learning::model) async fn from_files(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    admit_invocation(runtime, requested_outputs, FUNCTION)?;
    let (Some(protofile), Some(datafile)) = (args.get(0), args.get(1)) else {
        return Err(invalid(
            FUNCTION,
            "a .prototxt file and a .caffemodel file are required",
        ));
    };
    let protofile = filename(protofile, FUNCTION)?;
    let datafile = filename(datafile, FUNCTION)?;
    let Options {
        input_size,
        mean,
        classes,
    } = options(args.range(2..)?)?;
    let proto = read_file(&protofile, text::MAX_BYTES, runtime, FUNCTION).await?;
    cancellation(runtime, FUNCTION)?;
    let _text_scratch = admit_parse(runtime, proto.len(), TEXT_SCRATCH_PER_BYTE, FUNCTION)?;
    let graph = deploy(&proto, FUNCTION)?;
    let plan = layers::admit(&graph, input_size, FUNCTION)?;
    let count = plan.classification_channels(OUTPUT_NAME, FUNCTION)?;
    if count > MAX_CLASSES {
        return Err(unsupported(
            FUNCTION,
            format!("classification supports at most {MAX_CLASSES} output classes"),
        ));
    }
    let mean = average_image(mean, plan.image_geometry())?;
    let classes = super::super::classification::imported_classes(classes, count, FUNCTION)?;
    let connections = plan.connections(Some(OUTPUT_NAME), FUNCTION)?;
    cancellation(runtime, FUNCTION)?;
    let data = read_file(
        &datafile,
        checkpoint::MAX_CHECKPOINT_BYTES,
        runtime,
        FUNCTION,
    )
    .await?;
    let _weight_scratch = admit_parse(runtime, data.len(), WEIGHT_SCRATCH_PER_BYTE, FUNCTION)?;
    cancellation(runtime, FUNCTION)?;
    use super::super::protobuf::ReadError;
    let checkpoint = checkpoint::checkpoint(&data).map_err(|error| match error {
        ReadError::Invalid(source) => invalid(FUNCTION, source),
        ReadError::Unsupported(source) => unsupported(FUNCTION, source),
    })?;
    let bound = checkpoint::bind(&plan, &checkpoint, FUNCTION)?;
    cancellation(runtime, FUNCTION)?;
    let mut layers = layers::materialize_bound(plan, &bound, mean, FUNCTION)?;
    layers.push(layer_object(
        K::ClassificationOutput.class(),
        "Classification Output",
        vec![("Classes", classes)],
        BTreeMap::from([(O::Name, Value::string(OUTPUT_NAME))]),
        FUNCTION,
    )?);
    // Temporary cell ownership is internal; the network builder publishes
    // the typed Layer column used by every canonical network class.
    let values =
        crate::execution::structure::cell::from_values(runtime, &[layers.len(), 1], &layers)?;
    let network = values.with_owned(|value| {
        let Value::Cell(layers) = value else {
            unreachable!("canonical layer construction")
        };
        let class = if connections.is_some() {
            super::super::DAG_NETWORK_CLASS
        } else {
            super::super::SERIES_NETWORK_CLASS
        };
        super::super::network_object_from_layer_graph(
            class,
            layers,
            connections,
            BTreeMap::new(),
            FUNCTION,
        )
    })?;
    if !matches!(&network, Value::Object(net) if net.property("Initialized") == Some(&Value::Bool(true)))
    {
        return Err(invalid(
            FUNCTION,
            "checkpoint did not initialize every imported parameter",
        ));
    }
    cancellation(runtime, FUNCTION)?;
    RootedValue::new(network).map_err(|error| error.into_runtime_error())
}
