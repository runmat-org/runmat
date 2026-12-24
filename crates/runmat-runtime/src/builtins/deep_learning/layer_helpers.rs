use super::*;
use runmat_builtins::{DeepLearningLayerKind, DeepLearningLayerOption};
use std::collections::{BTreeMap, HashSet};

pub(in crate::builtins::deep_learning) mod options;

/// An omitted marker keeps the standard MATLAB and historical MAT behavior.
/// A bias-free imported layer can expose an empty Bias but owns no such slot.
pub(super) fn layer_has_bias(
    layer: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<bool> {
    let property = runmat_builtins::DeepLearningLayerStructuralProperty::HasBias.canonical_name();
    let has_bias = layer
        .property(property)
        .map(|value| logical_scalar(value, function, property))
        .transpose()?
        .unwrap_or(true);
    if !has_bias
        && layer.property("Bias").is_some_and(|value| {
            !matches!(value, Value::Tensor(tensor) if tensor.shape() == [0, 0]
                && matches!(tensor.numeric_dtype(), runmat_value::NumericDType::F32 | runmat_value::NumericDType::F64))
        })
    {
        return Err(deep_learning_error(
            function,
            format!("{function}: a bias-free layer cannot contain a Bias parameter"),
        ));
    }
    Ok(has_bias)
}

pub(in crate::builtins) fn layer_object(
    class_name: runmat_types::StaticClassIdentity,
    type_name: &str,
    mut properties: Vec<(&str, Value)>,
    mut extra: BTreeMap<DeepLearningLayerOption, Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let mut owned_properties = properties
        .drain(..)
        .map(|(name, value)| (name.to_string(), value))
        .collect::<Vec<_>>();
    let mut name = String::new();
    let mut description = String::new();
    let kind = DeepLearningLayerKind::from_identity(&class_name.owned())
        .ok_or_else(|| deep_learning_error(function, format!("{function}: unknown layer class")))?;
    if let Some(value) = extra.remove(&DeepLearningLayerOption::Name) {
        name = layer_name(&value, function)?;
    }
    if let Some(value) = extra.remove(&DeepLearningLayerOption::Description) {
        description = scalar_text(&value, function)?;
    }
    owned_properties.push(("Type".to_string(), Value::string(type_name.to_string())));
    super::class_registration::ensure_layer_class_registered(kind);
    let name = if publishes_fixed_ports(kind) {
        owned_properties
            .extend(port_properties(kind, function)?.map(|(name, value)| (name.into(), value)));
        character_row(&name)
    } else if kind == DeepLearningLayerKind::Gru
        || kind == DeepLearningLayerKind::OnnxPlaceholder
        || kind.has_numbered_data_inputs()
    {
        character_row(&name)
    } else {
        Value::string(name)
    };
    owned_properties.push(("Name".to_string(), name));
    owned_properties.push(("Description".to_string(), Value::string(description)));
    for (key, value) in extra {
        owned_properties.push((key.canonical_name().to_string(), value));
    }
    object_with_identity(class_name, owned_properties)
}

pub(super) fn publishes_fixed_ports(kind: DeepLearningLayerKind) -> bool {
    matches!(
        kind,
        DeepLearningLayerKind::Input
            | DeepLearningLayerKind::ImageInput
            | DeepLearningLayerKind::Dropout
            | DeepLearningLayerKind::Gelu
            | DeepLearningLayerKind::Softmax
            | DeepLearningLayerKind::BatchNormalization
    ) || kind.is_spatial_convolution()
        || kind.is_spatial_pool()
        || kind.is_image_flatten()
}

pub(super) fn port_properties(
    kind: DeepLearningLayerKind,
    function: &'static str,
) -> BuiltinResult<[(&'static str, Value); 4]> {
    let inputs = usize::from(!kind.is_input());
    let ports = |port: Option<&str>| -> BuiltinResult<Value> {
        let names = port.into_iter().map(character_row).collect::<Vec<_>>();
        let count = names.len();
        runmat_value::CellArray::new(names, count, count)
            .map(Value::Cell)
            .map_err(|error| deep_learning_error(function, error))
    };
    Ok([
        ("NumInputs", Value::Num(inputs as f64)),
        ("NumOutputs", Value::Num(1.0)),
        ("InputNames", ports((inputs != 0).then_some("in"))?),
        ("OutputNames", ports(Some("out"))?),
    ])
}

pub(super) fn layer_name(value: &Value, function: &'static str) -> BuiltinResult<String> {
    if matches!(value, Value::CharArray(chars) if chars.shape() == [0, 0]) {
        Ok(String::new())
    } else {
        scalar_text(value, function)
    }
}

pub(super) fn character_row(text: &str) -> Value {
    Value::CharArray(if text.is_empty() {
        runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).expect("empty character array")
    } else {
        runmat_value::CharArray::new_row(text)
    })
}

pub(super) fn recurrent_port_properties(
    input: bool,
    output: bool,
    function: &'static str,
) -> BuiltinResult<[(&'static str, Value); 4]> {
    let names = |primary, state| {
        let mut ports = vec![character_row(primary)];
        if state {
            ports.push(character_row("hidden"));
        }
        let count = ports.len();
        runmat_value::CellArray::new(ports, 1, count)
            .map(Value::Cell)
            .map_err(|error| deep_learning_error(function, error))
    };
    Ok([
        ("NumInputs", Value::Num((1 + usize::from(input)) as f64)),
        ("InputNames", names("in", input)?),
        ("NumOutputs", Value::Num((1 + usize::from(output)) as f64)),
        ("OutputNames", names("out", output)?),
    ])
}

pub(super) fn parse_layer_options(
    args: crate::call::FunctionArgumentView<'_>,
    kind: DeepLearningLayerKind,
    function: &'static str,
) -> BuiltinResult<BTreeMap<DeepLearningLayerOption, Value>> {
    let Some(names) = runmat_builtins::layer_option_offsets(args.len()) else {
        return Err(deep_learning_error(
            function,
            format!("{function}: name-value options must be paired"),
        ));
    };
    let mut parsed = BTreeMap::new();
    for i in names {
        let name = scalar_text(&args[i], function)?;
        let option = kind.option(&name).ok_or_else(|| {
            deep_learning_error(
                function,
                format!("{function}: {name} is not a supported option for this layer"),
            )
        })?;
        options::validate(kind, option, &args[i + 1], function)?;
        if parsed.insert(option, args[i + 1].clone()).is_some() {
            return Err(deep_learning_error(
                function,
                format!(
                    "{function}: {} is specified more than once",
                    option.canonical_name()
                ),
            ));
        }
    }
    Ok(parsed)
}

pub(in crate::builtins) fn parse_name_values(
    args: crate::call::BuiltinArguments,
    descriptor: &runmat_builtins::BuiltinDescriptor,
    prefix: usize,
    function: &'static str,
) -> BuiltinResult<std::collections::BTreeMap<String, Value>> {
    let names = descriptor
        .option_offsets(prefix, args.len())
        .ok_or_else(|| {
            deep_learning_error(
                function,
                format!("{function}: name-value options must be paired"),
            )
        })?;
    let mut map = std::collections::BTreeMap::new();
    for idx in names {
        let name = scalar_text(&args[idx], function)?.to_ascii_lowercase();
        map.insert(name, args[idx + 1].clone());
    }
    Ok(map)
}

pub(in crate::builtins) fn layers_from_value<'a>(
    value: &'a Value,
    function: &'static str,
) -> BuiltinResult<&'a [Value]> {
    super::model::layers_from_network_ref(value, function)
}

pub(in crate::builtins) fn layer_names(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<Vec<String>> {
    let mut names = Vec::with_capacity(layers.len());
    let mut reserved = HashSet::new();
    for layer in layers {
        match layer {
            Value::Object(object) => {
                let name = object
                    .properties()
                    .get("Name")
                    .and_then(|value| layer_name(value, function).ok())
                    .filter(|name| !name.is_empty());
                if let Some(name) = &name {
                    reserved.insert(name.clone());
                }
                names.push(name);
            }
            other => {
                return Err(deep_learning_error(
                    function,
                    format!(
                        "{function}: layer list contains non-object value {__vt_other}",
                        __vt_other = crate::value_text!(other)
                    ),
                ));
            }
        }
    }
    Ok(names
        .into_iter()
        .enumerate()
        .map(|(idx, name)| {
            name.unwrap_or_else(|| {
                let base = format!("layer_{}", idx + 1);
                if reserved.insert(base.clone()) {
                    return base;
                }
                for suffix in 2..=layers.len() {
                    let candidate = format!("{base}_{suffix}");
                    if reserved.insert(candidate.clone()) {
                        return candidate;
                    }
                }
                unreachable!("at most Layers.len() - 1 other names can be reserved")
            })
        })
        .collect())
}
