//! Publication of a lowered plan as a dlnetwork or DAGNetwork.
use super::*;

impl Plan<'_> {
    pub(in super::super) fn check_target(&self, output: &Output<'_>) -> Result<()> {
        if matches!(self.output_geometry, Geometry::Image(_))
            && matches!(output, Output::Classification(_))
        {
            return Err(Unsupported(
                "TensorFlow spatial output requires TargetNetwork='dlnetwork' or OutputLayerType='regression'",
            ));
        }
        Ok(())
    }

    pub(in super::super) fn publish(
        self,
        output: Output<'_>,
        runtime: Option<&RuntimeContext>,
        name: &'static str,
    ) -> BuiltinResult<RootedValue> {
        use super::super::super::{construction, imported_classes, topology};
        use runmat_types::standard::{DAG_NETWORK, DL_NETWORK};

        self.check_target(&output)
            .map_err(super::super::model_error)?;
        let options = |name: String| BTreeMap::from([(O::Name, Value::string(name))]);
        let names = self.layer_names();
        let mut input = options(names[0].clone());
        input.insert(O::Normalization, Value::string("none"));
        let mut layers = vec![match self.input_geometry {
            Geometry::Feature(features) => layer_object(
                K::FeatureInput.class(),
                "Feature Input",
                vec![("InputSize", Value::Num(features as f64))],
                input,
                name,
            )?,
            Geometry::Image([height, width, channels]) => image_input::from_image_size(
                &ImageInputSize {
                    height,
                    width,
                    channels,
                },
                [height, width, channels]
                    .into_iter()
                    .map(|extent| extent as f64)
                    .collect(),
                input,
                name,
            )?,
        }];
        let sequential = self
            .inputs
            .iter()
            .enumerate()
            .all(|(position, inputs)| inputs.as_slice() == [position]);
        for (position, step) in self.steps.into_iter().enumerate() {
            let layer_name = names[position + 1].clone();
            let layer = match step {
                Step::Dense { weights, bias } => {
                    let weights = weights.into_tensor().map_err(super::super::model_error)?;
                    let units = weights.shape()[0];
                    let mut options = options(layer_name);
                    options.insert(O::Weights, Value::Tensor(weights));
                    let (bias, bias_mode) = match bias {
                        Some(bias) => (
                            Value::Tensor(bias.into_tensor().map_err(super::super::model_error)?),
                            BiasMode::AfterDot,
                        ),
                        None => (
                            super::super::super::tensor_value(vec![], vec![0, 0], name)?,
                            BiasMode::Absent,
                        ),
                    };
                    options.insert(O::Bias, bias);
                    fully_connected_object_with_bias_mode(units, options, bias_mode, name)?
                }
                Step::Conv {
                    geometry,
                    channels,
                    weights,
                    bias,
                } => convolution_2d(
                    geometry,
                    channels,
                    &layer_name,
                    Value::Tensor(weights.into_tensor().map_err(super::super::model_error)?),
                    bias.map(|bias| bias.into_tensor().map(Value::Tensor))
                        .transpose()
                        .map_err(super::super::model_error)?,
                    name,
                )?,
                Step::Pool(spec) => pooling_2d(spec, &layer_name, name)?,
                Step::FlattenImage => layer_object(
                    K::KerasFlattenCStyle.class(),
                    "Flatten",
                    vec![],
                    options(layer_name),
                    name,
                )?,
                Step::Relu => {
                    layer_object(K::Relu.class(), "ReLU", vec![], options(layer_name), name)?
                }
                Step::Softmax => layer_object(
                    K::Softmax.class(),
                    "Softmax",
                    vec![],
                    options(layer_name),
                    name,
                )?,
                Step::DepthConcat(count) => layer_object(
                    K::DepthConcatenation.class(),
                    "Depth concatenation",
                    crate::builtins::deep_learning::graph::addition_ports(count, name)?.into(),
                    options(layer_name),
                    name,
                )?,
            };
            layers.push(layer);
        }
        let tail = names.last().expect("input layer").clone();
        let legacy_output = match output {
            Output::None => None,
            Output::Regression => Some((K::RegressionOutput, "Regression Output", vec![])),
            Output::Classification(classes) => {
                let Geometry::Feature(features) = self.output_geometry else {
                    unreachable!("validated legacy output geometry");
                };
                if features > MAX_CLASSES {
                    return Err(super::super::unsupported(
                        "TensorFlow classifier exceeds the class limit",
                    ));
                }
                Some((
                    K::ClassificationOutput,
                    "Classification Output",
                    vec![("Classes", imported_classes(classes, features, name)?)],
                ))
            }
        };
        // MATLAB names the appended output layer after the layer it reads
        // (`ClassificationLayer_activation_1` in the R2026a examples).
        let output_name = match &legacy_output {
            Some((K::ClassificationOutput, ..)) => format!("ClassificationLayer_{tail}"),
            _ => format!("RegressionLayer_{tail}"),
        };
        let legacy = legacy_output.is_some();
        let class = if let Some((kind, label, properties)) = legacy_output {
            layers.push(layer_object(
                kind.class(),
                label,
                properties,
                options(output_name.clone()),
                name,
            )?);
            DAG_NETWORK
        } else {
            DL_NETWORK
        };
        let connections = if sequential {
            topology::sequential_connections(&layers, name)?
        } else {
            // Branched graphs name each edge; a multi-input layer receives
            // its operands on in1..inN in TensorFlow operand order.
            let (mut sources, mut destinations) = (Vec::new(), Vec::new());
            for (position, inputs) in self.inputs.iter().enumerate() {
                let target = &names[position + 1];
                for (port, &source) in inputs.iter().enumerate() {
                    sources.push(names[source].clone());
                    destinations.push(if inputs.len() > 1 {
                        format!("{target}/in{}", port + 1)
                    } else {
                        target.clone()
                    });
                }
            }
            if legacy {
                sources.push(tail);
                destinations.push(output_name);
            }
            topology::connection_rows(sources, destinations, name)?
        };
        let (layers, _roots) = construction::copy_layers_for_network(&layers)?;
        let network = construction::network_object_from_layer_graph(
            class,
            layers,
            Some(connections),
            BTreeMap::new(),
            name,
        )?;
        RootedValue::in_optional_context(network, runtime)
    }

    /// Layer names: the input takes the serving signature's input key (the
    /// Keras InputLayer name), and each step takes the Keras layer scope of
    /// the node it lowers (`model_1/conv2d_1/Conv2D` gives `conv2d_1`). A
    /// node without a scope, or a second step in one scope (a fused Dense
    /// activation), falls back to the operator label.
    fn layer_names(&self) -> Vec<String> {
        let mut names = vec![self.input.key.to_string()];
        let mut seen = BTreeSet::from([self.input.key.to_string()]);
        for (position, (step, node)) in self.steps.iter().zip(&self.nodes).enumerate() {
            let scope = node.rsplit('/').nth(1).filter(|scope| !scope.is_empty());
            let label = step.label();
            let candidates = [
                scope.map(str::to_string),
                scope.map(|scope| format!("{scope}_{label}")),
                Some(format!("{label}_{}", position + 1)),
            ];
            let mut chosen = candidates
                .into_iter()
                .flatten()
                .find(|candidate| !seen.contains(candidate))
                .unwrap_or_else(|| format!("{label}_{}", position + 1));
            let mut suffix = 1;
            while seen.contains(&chosen) {
                suffix += 1;
                chosen = format!("{label}_{}_{suffix}", position + 1);
            }
            seen.insert(chosen.clone());
            names.push(chosen);
        }
        names
    }
}
