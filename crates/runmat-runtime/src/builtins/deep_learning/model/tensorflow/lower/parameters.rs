//! Learnable parameters: frozen constants, checkpoint bindings and bias folding.
use super::*;

impl ParameterTarget {
    pub(super) fn shape(&self) -> &[usize] {
        match self {
            Self::Linear(shape) => shape,
            Self::Hwio(shape) => shape,
            Self::SpatialBias(shape) => shape,
        }
    }

    pub(super) fn tensor(self, source: Cow<'_, NumericStorage>) -> Result<Tensor> {
        let data = match self {
            Self::Linear(_) | Self::SpatialBias(_) => source.into_owned(),
            Self::Hwio(shape) => spatial::hwio(&source, shape)?,
        };
        Tensor::from_numeric_storage(data, self.shape().to_vec())
            .map_err(|_| Invalid("invalid TensorFlow parameter tensor"))
    }
}

impl<'a> Lowering<'a, '_> {
    pub(super) fn parameter(
        &mut self,
        operand: &Operand<'a>,
        target: ParameterTarget,
        dtype: Float,
    ) -> Result<Parameter<'a>> {
        let bytes = target
            .shape()
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .and_then(|count| count.checked_mul(dtype.width()))
            .filter(|size| *size <= MAX_TENSOR_BYTES)
            .ok_or(Invalid(
                "TensorFlow parameter exceeds the tensor byte limit",
            ))?;
        // A frozen source was already charged on decode. A checkpoint HWIO
        // binding holds both the decoded source and the permuted destination.
        let bytes = if matches!(
            (operand, target),
            (Operand::Variable(_), ParameterTarget::Hwio(_))
        ) {
            2 * bytes
        } else {
            bytes
        };
        self.constant_bytes = self.constant_bytes.checked_sub(bytes).ok_or(Invalid(
            "TensorFlow imported learnables exceed the byte limit",
        ))?;
        match operand {
            Operand::Constant(value) => target
                .tensor(Cow::Borrowed(&value.data))
                .map(Parameter::Frozen),
            Operand::Variable(resource) => {
                if !self.variables_used.insert(resource.key) {
                    return Err(Unsupported(
                        "shared TensorFlow learnables cannot be split into independent slots",
                    ));
                }
                Ok(Parameter::Checkpoint {
                    resource: resource.clone(),
                    target,
                })
            }
            _ => Err(Invalid("TensorFlow operand does not bind a parameter")),
        }
    }

    pub(super) fn bind_bias(&mut self, flow: Flow, offset: &Operand<'a>) -> Result<Operand<'a>> {
        let width = match flow.geometry {
            Geometry::Feature(width) | Geometry::Image([_, _, width]) => width,
        };
        if offset.parameter_shape() != Some(&[width][..]) {
            return Err(Invalid(
                "TensorFlow BiasAdd requires one bias value per channel",
            ));
        }
        // The bias folds into the kernel that produced `flow`, so no other
        // step may have read the pre-bias value.
        let layer = self.producers[flow.index];
        if self.consumed.contains(&flow.index) || self.retired.contains(&flow.index) || layer == 0 {
            return Err(Unsupported(
                "TensorFlow BiasAdd requires an unread MatMul or Conv2D result",
            ));
        }
        let target = match (flow.geometry, &self.steps[layer - 1]) {
            (Geometry::Feature(_), Step::Dense { bias: None, .. }) => {
                ParameterTarget::Linear([width, 1])
            }
            (Geometry::Image(_), Step::Conv { bias: None, .. }) => {
                ParameterTarget::SpatialBias([1, 1, width])
            }
            (_, Step::Conv { .. } | Step::Dense { .. }) => {
                return Err(Unsupported("TensorFlow kernel already has a BiasAdd"));
            }
            _ => {
                return Err(Unsupported(
                    "TensorFlow BiasAdd requires a preceding MatMul or Conv2D",
                ))
            }
        };
        let offset = self.parameter(offset, target, flow.dtype)?;
        // Both paths add the native-precision bias once after accumulation.
        match &mut self.steps[layer - 1] {
            Step::Dense { bias, .. } => *bias = Some(offset),
            Step::Conv { geometry, bias, .. } => {
                geometry.has_bias = true;
                *bias = Some(offset);
            }
            _ => unreachable!("validated TensorFlow kernel"),
        }
        // The old producer still denotes the unmodified value. Retiring it
        // prevents later consumers from using the pre-bias port.
        self.retired.insert(flow.index);
        Ok(self.advance(layer, flow.geometry, flow.dtype))
    }
}

impl Plan<'_> {
    pub(in super::super) fn needs_checkpoint(&self) -> bool {
        self.steps.iter().any(|step| match step {
            Step::Dense { weights, bias } | Step::Conv { weights, bias, .. } => {
                matches!(weights, Parameter::Checkpoint { .. })
                    || matches!(bias, Some(Parameter::Checkpoint { .. }))
            }
            _ => false,
        })
    }

    pub(in super::super) fn bind_checkpoint(
        &mut self,
        index: &checkpoint::Index<'_>,
        shard: &[u8],
    ) -> Result<()> {
        let mut budget = MAX_CONSTANT_AND_WEIGHT_BYTES;
        let parameters = self
            .steps
            .iter_mut()
            .flat_map(Step::parameters)
            .flatten()
            .collect::<Vec<_>>();
        let mut spans = Vec::new();
        for parameter in &parameters {
            if let Parameter::Checkpoint { resource, .. } = &**parameter {
                spans.push(index.span(
                    resource.key,
                    resource.dtype,
                    &resource.shape,
                    shard.len(),
                )?);
            }
        }
        spans.sort_unstable_by_key(|span| span.start);
        if spans.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(Invalid(
                "TensorFlow checkpoint learnables have overlapping shard extents",
            ));
        }
        for parameter in parameters {
            if let Parameter::Checkpoint { resource, target } = parameter {
                let value = index.numeric(
                    shard,
                    resource.key,
                    resource.dtype,
                    &resource.shape,
                    &mut budget,
                )?;
                *parameter = Parameter::Frozen(target.tensor(Cow::Owned(value.data))?);
            }
        }
        Ok(())
    }
}

impl Parameter<'_> {
    pub(super) fn into_tensor(self) -> Result<Tensor> {
        match self {
            Self::Frozen(tensor) => Ok(tensor),
            Self::Checkpoint { .. } => Err(Invalid("TensorFlow checkpoint is not fully bound")),
        }
    }
}
