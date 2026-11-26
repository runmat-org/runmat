use runmat_builtins::{
    DeepLearningLayerKind, DeepLearningLayerOption, LayerOptionDefault,
    CLASSIFICATION_OUTPUT_LAYER_CLASS, CONVOLUTION_1D_LAYER_CLASS, DROPOUT_LAYER_CLASS,
    ELU_LAYER_CLASS, FEATURE_INPUT_LAYER_CLASS, FULLY_CONNECTED_LAYER_CLASS,
    GLOBAL_AVERAGE_POOLING_1D_LAYER_CLASS, IMAGE_INPUT_LAYER_CLASS, INPUT_LAYER_CLASS,
    LAYER_NORMALIZATION_LAYER_CLASS, REGRESSION_OUTPUT_LAYER_CLASS, RELU_LAYER_CLASS,
    SEQUENCE_INPUT_LAYER_CLASS, SOFTMAX_LAYER_CLASS,
};
use runmat_macros::runtime_builtin;
use runmat_value::{ObjectInstance, Value};

use crate::{gather_if_needed_async, BuiltinResult};

use super::{
    deep_learning_error, layer_object, numeric_scalar, numeric_vector, positive_usize, scalar_text,
    tensor_value,
};

pub(super) mod image;
pub(super) mod image_input;
pub(super) mod spatial;

// Structural layer dimensions are exposed as double-valued metadata. Admit
// only integers that retain their value through that representation boundary.
fn metadata_size(value: &Value, function: &'static str, label: &str) -> BuiltinResult<usize> {
    let size = positive_usize(value, function, label)?;
    if !crate::builtins::common::validation::native_integer_value_is_exact_f64(value) {
        return Err(deep_learning_error(
            function,
            format!("{function}: {label} cannot be represented exactly in layer metadata"),
        ));
    }
    Ok(size)
}

fn metadata_sizes(value: &Value, function: &'static str, label: &str) -> BuiltinResult<Vec<usize>> {
    let sizes = numeric_vector(value, function, label)?;
    if sizes.is_empty()
        || !crate::builtins::common::validation::native_integer_value_is_exact_f64(value)
    {
        return Err(deep_learning_error(
            function,
            format!("{function}: {label} must contain exactly representable positive dimensions"),
        ));
    }
    Ok(sizes)
}

async fn admitted_layer_options(
    rest: crate::call::BuiltinArguments,
    function: &'static str,
) -> BuiltinResult<std::collections::BTreeMap<DeepLearningLayerOption, Value>> {
    let kind = DeepLearningLayerKind::from_constructor(function)
        .expect("layer constructor must have a catalog identity");
    let mut options = super::layer_helpers::parse_layer_options(rest.view(), kind, function)?;
    for (option, value) in &mut options {
        if super::layer_helpers::options::requires_host_control(*option) {
            *value = gather_if_needed_async(value).await?;
            super::layer_helpers::options::validate(kind, *option, value, function)?;
        }
    }
    Ok(options)
}

fn declared_constructor_default(
    kind: DeepLearningLayerKind,
    option: DeepLearningLayerOption,
) -> Value {
    match option
        .default_for(kind)
        .expect("constructor property must have a declared catalog default")
    {
        LayerOptionDefault::Text(value) => Value::String(value.into()),
        LayerOptionDefault::Number(value) => Value::Num(value),
        LayerOptionDefault::Bool(value) => Value::Bool(value),
        LayerOptionDefault::EmptyNumeric => tensor_value(Vec::new(), vec![0, 0], "imageInputLayer")
            .expect("empty numeric layer default"),
    }
}

#[runtime_builtin(
    name = "imageInputLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn image_input_layer_builtin(
    input_size: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    image_input::construct(&input_size, rest).await
}

fn preflight_layer_options(
    rest: crate::call::FunctionArgumentView<'_>,
    function: &'static str,
) -> BuiltinResult<()> {
    let kind = DeepLearningLayerKind::from_constructor(function)
        .expect("layer constructor must have a catalog identity");
    super::layer_helpers::parse_layer_options(rest, kind, function).map(|_| ())
}

fn is_numeric_scalar(value: &Value) -> bool {
    match value {
        Value::Num(n) => n.is_finite(),
        Value::Int(_) => true,
        Value::Tensor(t) => {
            crate::builtins::common::tensor::is_scalar_tensor(t)
                && crate::builtins::common::tensor::tensor_value_f64(t, 0).is_finite()
        }
        Value::GpuTensor(handle) => {
            handle.shape().iter().all(|dimension| *dimension == 1)
                && runmat_accelerate_api::handle_storage(handle)
                    == runmat_accelerate_api::GpuTensorStorage::Real
                && !runmat_accelerate_api::handle_is_logical(handle)
        }
        _ => false,
    }
}

#[runtime_builtin(
    name = "fullyConnectedLayer",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn fully_connected_layer_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    output_size: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output(
        "fullyConnectedLayer",
        &runmat_builtins::LAYER_INVALID_INPUT,
    )?;
    let output_size = metadata_size(&output_size, "fullyConnectedLayer", "outputSize")?;
    let mut options = rest;
    if options.first().is_some_and(|value| {
        is_numeric_scalar(value)
            || scalar_text(value, "fullyConnectedLayer").is_ok_and(|text| {
                runmat_builtins::DeepLearningDenseOperationDimension::from_name(&text).is_some()
            })
    }) {
        let dimension = options.pop_front().expect("validated argument prefix");
        let source = options.into_function_arguments();
        let operation = Value::String(
            crate::call::argument_text::copy_str("OperationDimension", runtime.as_ref())?.into(),
        );
        options = crate::execution::RootedValues::transform_arguments(
            &source,
            source.len() + 2,
            None,
            runtime.as_ref(),
            |index| {
                Ok(match index {
                    0 => operation.clone(),
                    1 => dimension.clone(),
                    index => source
                        .get(index - 2)
                        .expect("fully connected option argument")
                        .clone(),
                })
            },
        )?
        .into();
    }
    fully_connected_object(
        output_size,
        admitted_layer_options(options, "fullyConnectedLayer").await?,
        "fullyConnectedLayer",
    )
}

pub(super) fn fully_connected_object(
    output_size: usize,
    options: std::collections::BTreeMap<DeepLearningLayerOption, Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    fully_connected_object_with_bias(output_size, options, true, function)
}

pub(super) fn fully_connected_object_with_bias(
    output_size: usize,
    options: std::collections::BTreeMap<DeepLearningLayerOption, Value>,
    has_bias: bool,
    function: &'static str,
) -> BuiltinResult<Value> {
    use super::model::execution::host::dense::BiasMode;
    fully_connected_object_with_bias_mode(
        output_size,
        options,
        if has_bias {
            BiasMode::Leading
        } else {
            BiasMode::Absent
        },
        function,
    )
}

pub(super) fn fully_connected_object_with_bias_mode(
    output_size: usize,
    options: std::collections::BTreeMap<DeepLearningLayerOption, Value>,
    bias: super::model::execution::host::dense::BiasMode,
    function: &'static str,
) -> BuiltinResult<Value> {
    use super::model::execution::host::dense::BiasMode;
    use runmat_builtins::DeepLearningLayerStructuralProperty as P;
    let mut properties = vec![("OutputSize", Value::Num(output_size as f64))];
    match bias {
        BiasMode::Absent => properties.push((P::HasBias.canonical_name(), Value::Bool(false))),
        BiasMode::AfterDot => {
            properties.push((P::DenseBiasAfterDot.canonical_name(), Value::Bool(true)))
        }
        BiasMode::Leading => {}
    }
    layer_object(
        FULLY_CONNECTED_LAYER_CLASS,
        "Fully Connected",
        properties,
        options,
        function,
    )
}

#[runtime_builtin(
    name = "featureInputLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn feature_input_layer_builtin(
    input_size: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output("featureInputLayer", &runmat_builtins::LAYER_INVALID_INPUT)?;
    let input_size = metadata_sizes(&input_size, "featureInputLayer", "inputSize")?;
    if input_size.len() > 1 {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::FEATURE_INPUT_VECTOR_EXTENSION,
            "featureInputLayer",
        )?;
    }
    layer_object(
        FEATURE_INPUT_LAYER_CLASS,
        "Feature Input",
        vec![(
            "InputSize",
            tensor_value(
                input_size.iter().map(|v| *v as f64).collect(),
                vec![1, input_size.len()],
                "featureInputLayer",
            )?,
        )],
        admitted_layer_options(rest, "featureInputLayer").await?,
        "featureInputLayer",
    )
}

#[runtime_builtin(
    name = "sequenceInputLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn sequence_input_layer_builtin(
    input_size: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output(
        "sequenceInputLayer",
        &runmat_builtins::LAYER_INVALID_INPUT,
    )?;
    let input_size = metadata_sizes(&input_size, "sequenceInputLayer", "inputSize")?;
    layer_object(
        SEQUENCE_INPUT_LAYER_CLASS,
        "Sequence Input",
        vec![(
            "InputSize",
            tensor_value(
                input_size.iter().map(|v| *v as f64).collect(),
                vec![1, input_size.len()],
                "sequenceInputLayer",
            )?,
        )],
        admitted_layer_options(rest, "sequenceInputLayer").await?,
        "sequenceInputLayer",
    )
}

#[runtime_builtin(
    name = "inputLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn input_layer_builtin(
    input_size: Value,
    mut rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const FUNCTION: &str = "inputLayer";
    super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let format = if rest.len().is_multiple_of(2) {
        String::new()
    } else {
        let value = rest.pop_front().expect("positional input format");
        super::model::input_spec::text(&value, FUNCTION)?
    };
    let extents = super::model::input_spec::parse_size(&input_size, FUNCTION)?;
    super::model::input_spec::parse_format(&format, &extents, FUNCTION)?;
    let rank = extents.len();
    let input_size = tensor_value(extents, vec![1, rank], FUNCTION)?;
    layer_object(
        INPUT_LAYER_CLASS,
        "Input",
        vec![
            ("InputSize", input_size),
            ("InputFormat", super::layer_helpers::character_row(&format)),
        ],
        admitted_layer_options(rest, FUNCTION).await?,
        FUNCTION,
    )
}

#[runtime_builtin(
    name = "dropoutLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn dropout_layer_builtin(
    mut rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const FUNCTION: &str = "dropoutLayer";
    super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let probability = if rest.len().is_multiple_of(2) {
        runmat_builtins::DROPOUT_DEFAULT_PROBABILITY
    } else {
        let value = rest.pop_front().expect("positional dropout probability");
        preflight_layer_options(rest.view(), FUNCTION)?;
        let runtime = crate::context::legacy::active();
        dropout_probability_control(&value, runtime.as_ref(), FUNCTION).await?
    };
    let layer = layer_object(
        DROPOUT_LAYER_CLASS,
        "Dropout",
        vec![("Probability", Value::Num(probability))],
        admitted_layer_options(rest, FUNCTION).await?,
        FUNCTION,
    )?;
    image::with_generated_description(layer)
}

pub(super) fn dropout_probability(value: &Value, function: &'static str) -> BuiltinResult<f64> {
    let probability = numeric_scalar(value, function, "Probability")?;
    if !runmat_builtins::valid_dropout_probability(probability) {
        return Err(deep_learning_error(
            function,
            format!("{function}: Probability must be in [0, 1)"),
        ));
    }
    Ok(probability)
}

async fn dropout_probability_control(
    value: &Value,
    runtime: Option<&crate::context::RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<f64> {
    if let Value::GpuTensor(handle) = value {
        if runmat_accelerate_api::handle_storage(handle)
            != runmat_accelerate_api::GpuTensorStorage::Real
            || runmat_accelerate_api::handle_is_logical(handle)
            || !handle.shape().iter().all(|&extent| extent == 1)
        {
            return Err(deep_learning_error(
                function,
                format!("{function}: Probability must be a real numeric scalar"),
            ));
        }
        let value = crate::dispatcher::gather_if_needed_in_context_async(value, runtime).await?;
        dropout_probability(&value, function)
    } else {
        dropout_probability(value, function)
    }
}

/// Validate stored-property writes after the ordinary class/access admission.
/// Value copies, nested writes, and MAT restoration retain the same layer types.
pub(crate) async fn normalize_layer_property_write(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    property: &str,
    value: Value,
) -> BuiltinResult<Value> {
    if object.selected_class().is_some() {
        return Ok(value);
    }
    let (function, dropout) = if object.class_name().is(INPUT_LAYER_CLASS) {
        ("inputLayer", false)
    } else if object.class_name().is(IMAGE_INPUT_LAYER_CLASS) {
        ("imageInputLayer", false)
    } else if object.class_name().is(DROPOUT_LAYER_CLASS) {
        ("dropoutLayer", true)
    } else {
        return Ok(value);
    };
    match property {
        "Name" => Ok(super::layer_helpers::character_row(
            &super::layer_helpers::layer_name(&value, function)?,
        )),
        "Probability" if dropout => dropout_probability_control(&value, runtime, function)
            .await
            .map(Value::Num),
        _ if object.class_name().is(IMAGE_INPUT_LAYER_CLASS) => {
            image_input::normalize_property_write(object, property, value, function)
        }
        _ => Ok(value),
    }
}

pub(crate) fn serialized_layer_kind(
    class: &runmat_types::ClassIdentity,
) -> Option<DeepLearningLayerKind> {
    DeepLearningLayerKind::from_identity(class).filter(|kind| {
        matches!(
            kind,
            DeepLearningLayerKind::Input
                | DeepLearningLayerKind::Dropout
                | DeepLearningLayerKind::Gru
                | DeepLearningLayerKind::FeatureInput
                | DeepLearningLayerKind::SequenceInput
                | DeepLearningLayerKind::FullyConnected
                | DeepLearningLayerKind::ImageInput
                | DeepLearningLayerKind::Addition
                | DeepLearningLayerKind::Relu
                | DeepLearningLayerKind::Elu
                | DeepLearningLayerKind::Gelu
                | DeepLearningLayerKind::Softmax
                | DeepLearningLayerKind::Convolution2D
                | DeepLearningLayerKind::GroupedConvolution2D
                | DeepLearningLayerKind::OnnxFlatten
                | DeepLearningLayerKind::KerasFlattenCStyle
                | DeepLearningLayerKind::Flatten
                | DeepLearningLayerKind::MaxPooling2D
                | DeepLearningLayerKind::AveragePooling2D
                | DeepLearningLayerKind::ClassificationOutput
                | DeepLearningLayerKind::RegressionOutput
        )
    })
}

pub(crate) fn ensure_serialized_layer_class_registered(kind: DeepLearningLayerKind) {
    super::class_registration::ensure_layer_class_registered(kind);
}

pub(crate) fn reconcile_serialized_layer(
    object: &mut ObjectInstance,
    kind: DeepLearningLayerKind,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    use super::arguments::DeepLearningObjectEdit as _;
    const FUNCTION: &str = "load";
    let _entry = runtime.map(crate::context::RuntimeContext::enter);
    let ports = match kind {
        DeepLearningLayerKind::Input => {
            super::model::input_spec::InputSpec::from_layer(object, FUNCTION)?;
            let name = object
                .property("Name")
                .ok_or_else(|| deep_learning_error(FUNCTION, "load: inputLayer is missing Name"))?;
            let name = super::layer_helpers::layer_name(name, FUNCTION)?;
            object.replace_dl_property("Name", super::layer_helpers::character_row(&name))?;
            super::layer_helpers::port_properties(kind, FUNCTION)?
        }
        DeepLearningLayerKind::Dropout => {
            let probability = object.property("Probability").ok_or_else(|| {
                deep_learning_error(FUNCTION, "load: dropoutLayer is missing Probability")
            })?;
            let probability = dropout_probability(probability, FUNCTION)?;
            let name = object.property("Name").ok_or_else(|| {
                deep_learning_error(FUNCTION, "load: dropoutLayer is missing Name")
            })?;
            let name = super::layer_helpers::layer_name(name, FUNCTION)?;
            object.replace_dl_property("Probability", Value::Num(probability))?;
            object.replace_dl_property("Name", super::layer_helpers::character_row(&name))?;
            super::layer_helpers::port_properties(kind, FUNCTION)?
        }
        DeepLearningLayerKind::Gru => {
            gru_reset_mode(object, FUNCTION)?;
            super::model::parameters::view_layers(&[Value::Object(object.clone())], FUNCTION)?;
            let flag = |name| {
                object
                    .property(name)
                    .map(|value| super::logical_scalar(value, FUNCTION, name))
                    .transpose()
                    .map(|flag| flag.unwrap_or(false))
            };
            super::layer_helpers::recurrent_port_properties(
                flag("HasStateInputs")?,
                flag("HasStateOutputs")?,
                FUNCTION,
            )?
        }
        DeepLearningLayerKind::FeatureInput | DeepLearningLayerKind::SequenceInput => {
            let input_size = object.property("InputSize").ok_or_else(|| {
                deep_learning_error(FUNCTION, "load: input layer is missing InputSize")
            })?;
            let extents = super::numeric_vector(input_size, FUNCTION, "InputSize")?;
            if extents.is_empty() {
                return Err(deep_learning_error(
                    FUNCTION,
                    "load: InputSize may not be empty",
                ));
            }
            return Ok(());
        }
        DeepLearningLayerKind::FullyConnected => {
            super::model::parameters::view_layers(&[Value::Object(object.clone())], FUNCTION)?;
            return Ok(());
        }
        DeepLearningLayerKind::ImageInput => {
            super::model::input_spec::ImageInputSize::from_layer(object, FUNCTION)?;
            super::model::plan::host::validate_serialized_controls(object, kind, FUNCTION)?;
            let name = object.property("Name").ok_or_else(|| {
                deep_learning_error(FUNCTION, "load: imageInputLayer is missing Name")
            })?;
            let name = super::layer_helpers::layer_name(name, FUNCTION)?;
            object.replace_dl_property("Name", super::layer_helpers::character_row(&name))?;
            super::layer_helpers::port_properties(kind, FUNCTION)?
        }
        DeepLearningLayerKind::Addition => {
            super::model::plan::host::validate_serialized_controls(object, kind, FUNCTION)?;
            let count = super::model::ports::numbered_data_input_count(object, FUNCTION)?;
            super::graph::addition_ports(count, FUNCTION)?
        }
        DeepLearningLayerKind::Relu
        | DeepLearningLayerKind::Elu
        | DeepLearningLayerKind::Gelu
        | DeepLearningLayerKind::Softmax
        | DeepLearningLayerKind::Convolution2D
        | DeepLearningLayerKind::GroupedConvolution2D
        | DeepLearningLayerKind::OnnxFlatten
        | DeepLearningLayerKind::KerasFlattenCStyle
        | DeepLearningLayerKind::Flatten
        | DeepLearningLayerKind::MaxPooling2D
        | DeepLearningLayerKind::AveragePooling2D
        | DeepLearningLayerKind::ClassificationOutput
        | DeepLearningLayerKind::RegressionOutput => {
            if kind == DeepLearningLayerKind::AveragePooling2D {
                super::model::execution::host::pooling::spatial::reconcile_average_padding(
                    object, FUNCTION,
                )?;
            }
            super::model::plan::host::validate_serialized_controls(object, kind, FUNCTION)?;
            if !super::layer_helpers::publishes_fixed_ports(kind) {
                return Ok(());
            }
            super::layer_helpers::port_properties(kind, FUNCTION)?
        }
        _ => unreachable!("serialized layer class admission"),
    };
    // The MAT decoder can decode a character-only cell as a string array.
    // Restore the cell-valued ports from the canonical class and controls.
    for (name, value) in ports {
        object.replace_dl_property(name, value)?;
    }
    Ok(())
}

#[runtime_builtin(
    name = "reluLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn relu_layer_builtin(
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output("reluLayer", &runmat_builtins::LAYER_INVALID_INPUT)?;
    layer_object(
        RELU_LAYER_CLASS,
        "ReLU",
        vec![],
        admitted_layer_options(rest, "reluLayer").await?,
        "reluLayer",
    )
}

#[runtime_builtin(
    name = "eluLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn elu_layer_builtin(rest: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    super::errors::admit_single_output("eluLayer", &runmat_builtins::LAYER_INVALID_INPUT)?;
    let mut args = rest;
    let leading_alpha = args.first().is_some_and(is_numeric_scalar);
    if leading_alpha {
        preflight_layer_options(
            args.view().range(1..).expect("ELU option suffix"),
            "eluLayer",
        )?;
    }
    let alpha = if args.first().is_some_and(is_numeric_scalar) {
        numeric_scalar(
            &gather_if_needed_async(&args.pop_front().expect("validated argument prefix")).await?,
            "eluLayer",
            "alpha",
        )?
    } else {
        1.0
    };
    layer_object(
        ELU_LAYER_CLASS,
        "ELU",
        vec![("Alpha", Value::Num(alpha))],
        admitted_layer_options(args, "eluLayer").await?,
        "eluLayer",
    )
}

#[runtime_builtin(
    name = "softmaxLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn softmax_layer_builtin(
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output("softmaxLayer", &runmat_builtins::LAYER_INVALID_INPUT)?;
    layer_object(
        SOFTMAX_LAYER_CLASS,
        "Softmax",
        vec![],
        admitted_layer_options(rest, "softmaxLayer").await?,
        "softmaxLayer",
    )
}

#[runtime_builtin(
    name = "classificationLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn classification_layer_builtin(
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output(
        "classificationLayer",
        &runmat_builtins::LAYER_INVALID_INPUT,
    )?;
    layer_object(
        CLASSIFICATION_OUTPUT_LAYER_CLASS,
        "Classification Output",
        vec![("Classes", Value::String("auto".into()))],
        admitted_layer_options(rest, "classificationLayer").await?,
        "classificationLayer",
    )
}

#[runtime_builtin(
    name = "regressionLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn regression_layer_builtin(
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output("regressionLayer", &runmat_builtins::LAYER_INVALID_INPUT)?;
    layer_object(
        REGRESSION_OUTPUT_LAYER_CLASS,
        "Regression Output",
        vec![],
        admitted_layer_options(rest, "regressionLayer").await?,
        "regressionLayer",
    )
}

#[runtime_builtin(
    name = "layerNormalizationLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn layer_normalization_layer_builtin(
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output(
        "layerNormalizationLayer",
        &runmat_builtins::LAYER_INVALID_INPUT,
    )?;
    layer_object(
        LAYER_NORMALIZATION_LAYER_CLASS,
        "Layer Normalization",
        vec![("Epsilon", Value::Num(1.0e-5))],
        admitted_layer_options(rest, "layerNormalizationLayer").await?,
        "layerNormalizationLayer",
    )
}

#[runtime_builtin(
    name = "globalAveragePooling1dLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn global_average_pooling_1d_layer_builtin(
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output(
        "globalAveragePooling1dLayer",
        &runmat_builtins::LAYER_INVALID_INPUT,
    )?;
    layer_object(
        GLOBAL_AVERAGE_POOLING_1D_LAYER_CLASS,
        "1-D Global Average Pooling",
        vec![],
        admitted_layer_options(rest, "globalAveragePooling1dLayer").await?,
        "globalAveragePooling1dLayer",
    )
}

#[runtime_builtin(
    name = "lstmLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn lstm_layer_builtin(
    num_hidden_units: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output("lstmLayer", &runmat_builtins::LAYER_INVALID_INPUT)?;
    recurrent_layer(
        "lstmLayer",
        DeepLearningLayerKind::Lstm,
        "LSTM",
        num_hidden_units,
        rest,
    )
    .await
}

#[runtime_builtin(
    name = "bilstmLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn bilstm_layer_builtin(
    num_hidden_units: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output("bilstmLayer", &runmat_builtins::LAYER_INVALID_INPUT)?;
    recurrent_layer(
        "bilstmLayer",
        DeepLearningLayerKind::Bilstm,
        "BiLSTM",
        num_hidden_units,
        rest,
    )
    .await
}

pub(super) async fn recurrent_layer(
    function: &'static str,
    kind: DeepLearningLayerKind,
    type_name: &str,
    num_hidden_units: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let units = metadata_size(&num_hidden_units, function, "numHiddenUnits")?;
    layer_object(
        kind.class(),
        type_name,
        vec![
            ("NumHiddenUnits", Value::Num(units as f64)),
            (
                DeepLearningLayerOption::OutputMode.canonical_name(),
                declared_constructor_default(kind, DeepLearningLayerOption::OutputMode),
            ),
        ],
        admitted_layer_options(rest, function).await?,
        function,
    )
}

#[runtime_builtin(
    name = "gruLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn gru_layer_builtin(
    num_hidden_units: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const FUNCTION: &str = "gruLayer";
    type O = DeepLearningLayerOption;
    let kind = DeepLearningLayerKind::Gru;
    super::errors::admit_single_output(FUNCTION, &runmat_builtins::LAYER_INVALID_INPUT)?;
    let units = metadata_size(&num_hidden_units, FUNCTION, "numHiddenUnits")?;
    let mut options = admitted_layer_options(rest, FUNCTION).await?;
    for option in [
        O::OutputMode,
        O::StateActivationFunction,
        O::GateActivationFunction,
        O::ResetGateMode,
        O::InputSize,
        O::HasStateInputs,
        O::HasStateOutputs,
    ] {
        options
            .entry(option)
            .or_insert_with(|| declared_constructor_default(kind, option));
    }
    for (option, default) in [
        (O::InputWeightsInitializer, "glorot"),
        (O::RecurrentWeightsInitializer, "orthogonal"),
        (O::BiasInitializer, "zeros"),
    ] {
        options
            .entry(option)
            .or_insert_with(|| Value::string(default));
    }
    for option in [
        O::InputWeights,
        O::RecurrentWeights,
        O::Bias,
        O::HiddenState,
    ] {
        if let std::collections::btree_map::Entry::Vacant(entry) = options.entry(option) {
            entry.insert(tensor_value(Vec::new(), vec![0, 0], FUNCTION)?);
        }
    }
    for (option, default) in [
        (O::InputWeightsLearnRateFactor, 1.0),
        (O::RecurrentWeightsLearnRateFactor, 1.0),
        (O::BiasLearnRateFactor, 1.0),
        (O::InputWeightsL2Factor, 1.0),
        (O::RecurrentWeightsL2Factor, 1.0),
        (O::BiasL2Factor, 0.0),
    ] {
        options.entry(option).or_insert(Value::Num(default));
    }
    for option in [
        O::OutputMode,
        O::StateActivationFunction,
        O::GateActivationFunction,
        O::ResetGateMode,
        O::InputSize,
        O::InputWeightsInitializer,
        O::RecurrentWeightsInitializer,
        O::BiasInitializer,
    ] {
        let control = options.get_mut(&option).expect("initialized GRU option");
        if let Ok(text) = scalar_text(control, FUNCTION) {
            let choices = match option {
                O::BiasInitializer => Some(&["zeros", "narrow-normal", "ones"][..]),
                O::InputWeightsInitializer | O::RecurrentWeightsInitializer => Some(
                    &[
                        "glorot",
                        "he",
                        "orthogonal",
                        "narrow-normal",
                        "zeros",
                        "ones",
                    ][..],
                ),
                _ => option.text_values_for(kind),
            };
            let choice = choices
                .and_then(|choices| choices.iter().find(|name| name.eq_ignore_ascii_case(&text)))
                .ok_or_else(|| {
                    deep_learning_error(
                        FUNCTION,
                        format!(
                            "{FUNCTION}: invalid {} option value",
                            option.canonical_name()
                        ),
                    )
                })?;
            *control = super::layer_helpers::character_row(choice);
        } else if option == O::InputSize {
            let size = metadata_size(control, FUNCTION, option.canonical_name())?;
            *control = Value::Num(size as f64);
        }
    }
    let mut properties = vec![("NumHiddenUnits", Value::Num(units as f64))];
    let state_port =
        |option| super::logical_scalar(&options[&option], FUNCTION, option.canonical_name());
    let has_input = state_port(O::HasStateInputs)?;
    let has_output = state_port(O::HasStateOutputs)?;
    options.insert(O::HasStateInputs, Value::Bool(has_input));
    options.insert(O::HasStateOutputs, Value::Bool(has_output));
    let state_shape = super::model::parameters::numeric_payload_shape(
        &options[&O::HiddenState],
        "HiddenState",
        FUNCTION,
    )?;
    if !state_shape.contains(&0) {
        if has_input {
            return Err(deep_learning_error(
                FUNCTION,
                "gruLayer: HiddenState must be empty when HasStateInputs is true",
            ));
        }
        if !matches!(state_shape, [n] | [n, 1] if *n == units)
            || !matches!(
                super::model::parameters::floating_precision(&options[&O::HiddenState]),
                Some(runmat_value::NumericDType::F32 | runmat_value::NumericDType::F64)
            )
        {
            return Err(deep_learning_error(
                FUNCTION,
                "gruLayer: HiddenState must be a single or double NumHiddenUnits-by-1 vector",
            ));
        }
    }
    properties.extend(super::layer_helpers::recurrent_port_properties(
        has_input, has_output, FUNCTION,
    )?);
    let layer = layer_object(kind.class(), "GRU", properties, options, FUNCTION)?;
    super::model::parameters::view_layers(std::slice::from_ref(&layer), FUNCTION)?;
    Ok(layer)
}

pub(in crate::builtins::deep_learning) fn gru_reset_mode(
    layer: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<runmat_builtins::DeepLearningGruResetGateMode> {
    use runmat_builtins::DeepLearningGruResetGateMode as Mode;
    let Some(value) = layer.property("ResetGateMode") else {
        return Ok(Mode::AfterMultiplication);
    };
    let name = scalar_text(value, function)?;
    Mode::from_name(&name).ok_or_else(|| {
        deep_learning_error(function, format!("{function}: invalid GRU ResetGateMode"))
    })
}

#[runtime_builtin(
    name = "convolution1dLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::layers"
)]
pub(super) async fn convolution_1d_layer_builtin(
    filter_size: Value,
    num_filters: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output(
        "convolution1dLayer",
        &runmat_builtins::LAYER_INVALID_INPUT,
    )?;
    let filter_size = metadata_size(&filter_size, "convolution1dLayer", "filterSize")?;
    let num_filters = metadata_size(&num_filters, "convolution1dLayer", "numFilters")?;
    layer_object(
        CONVOLUTION_1D_LAYER_CLASS,
        "1-D Convolution",
        vec![
            ("FilterSize", Value::Num(filter_size as f64)),
            ("NumFilters", Value::Num(num_filters as f64)),
            (
                DeepLearningLayerOption::Stride.canonical_name(),
                declared_constructor_default(
                    DeepLearningLayerKind::Convolution1D,
                    DeepLearningLayerOption::Stride,
                ),
            ),
            (
                DeepLearningLayerOption::Padding.canonical_name(),
                declared_constructor_default(
                    DeepLearningLayerKind::Convolution1D,
                    DeepLearningLayerOption::Padding,
                ),
            ),
        ],
        admitted_layer_options(rest, "convolution1dLayer").await?,
        "convolution1dLayer",
    )
}

#[cfg(test)]
#[path = "layers/identity_tests.rs"]
mod identity_tests;

#[cfg(test)]
#[path = "layers/residency_tests.rs"]
mod residency_tests;
