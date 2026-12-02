//! ONNX NCHW nodes mapped to the shared image geometry and parameter owners.

use std::{collections::BTreeMap, num::NonZeroUsize};

use runmat_value::{NumericStorage, Tensor};

use super::{
    charge, conv::spatial as conv, fail, initializer, integer, no_attributes,
    pooling::spatial as pool, read, unsupported, BuiltinResult, Geometry, Layer, Tensors,
};

type Attributes<'wire> = BTreeMap<&'wire str, read::Attribute<'wire>>;

pub(super) fn admit(
    node: &read::Node<'_>,
    opset: i64,
    tensors: &Tensors<'_, '_>,
    geometry: Geometry,
    dtype: u64,
    remaining_bytes: &mut usize,
    function: &'static str,
) -> BuiltinResult<(Layer, Geometry)> {
    let Geometry::Image([height, width, channels]) = geometry else {
        return Err(unsupported(
            function,
            format!("{} requires a rank-4 BCSS image", node.op),
        ));
    };
    let spatial = [height, width];
    if node.op == "Conv" {
        convolution(
            node,
            tensors,
            spatial,
            channels,
            dtype,
            remaining_bytes,
            function,
        )
    } else {
        pooling(node, opset, spatial, channels, function)
    }
}

fn extents<const N: usize>(
    attrs: &mut Attributes<'_>,
    key: &str,
    allows_zero: bool,
    function: &'static str,
) -> BuiltinResult<Option<[usize; N]>> {
    let Some(attr) = attrs.remove(key) else {
        return Ok(None);
    };
    let read::Attribute::Integers(dims) = attr else {
        return Err(fail(function, format!("{key} must be an integer list")));
    };
    if dims.len() != N {
        return Err(fail(function, format!("{key} must contain {N} extents")));
    }
    let mut output = [0; N];
    for (slot, value) in output.iter_mut().zip(dims) {
        let size = u32::try_from(value)
            .ok()
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| allows_zero || *value != 0)
            .ok_or_else(|| fail(function, format!("{key} contains an invalid extent")))?;
        *slot = size;
    }
    Ok(Some(output))
}

fn padding(
    attrs: &mut Attributes<'_>,
    spatial: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    function: &'static str,
) -> BuiltinResult<[usize; 4]> {
    let pads = extents::<4>(attrs, "pads", true, function)?;
    let auto = match attrs.remove("auto_pad") {
        None => "NOTSET",
        Some(read::Attribute::String(value)) => value,
        _ => return Err(fail(function, "auto_pad must be a string")),
    };
    if auto == "NOTSET" {
        let [top, left, bottom, right] = pads.unwrap_or([0; 4]);
        return Ok([top, bottom, left, right]);
    }
    if pads.is_some() {
        return Err(fail(
            function,
            "auto_pad and explicit pads cannot be combined",
        ));
    }
    if auto == "VALID" {
        return Ok([0; 4]);
    }
    if !matches!(auto, "SAME_UPPER" | "SAME_LOWER") {
        return Err(fail(function, "invalid ONNX auto_pad value"));
    }
    let overflow = || fail(function, "ONNX padded geometry overflows");
    let mut result = [0; 4];
    for axis in 0..2 {
        let effective = (kernel[axis] - 1)
            .checked_mul(dilation[axis])
            .and_then(|extent| extent.checked_add(1))
            .ok_or_else(overflow)?;
        let output = spatial[axis].div_ceil(stride[axis]);
        let total = (output - 1)
            .checked_mul(stride[axis])
            .and_then(|origin| origin.checked_add(effective))
            .ok_or_else(overflow)?
            .saturating_sub(spatial[axis]);
        let left = if auto == "SAME_LOWER" {
            total.div_ceil(2)
        } else {
            total / 2
        };
        let right = total - left;
        if u32::try_from(left).is_err() || u32::try_from(right).is_err() {
            return Err(overflow());
        }
        result[axis * 2] = left;
        result[axis * 2 + 1] = right;
    }
    Ok(result)
}

fn convolution(
    node: &read::Node<'_>,
    tensors: &Tensors<'_, '_>,
    spatial: [usize; 2],
    channels: usize,
    dtype: u64,
    remaining: &mut usize,
    function: &'static str,
) -> BuiltinResult<(Layer, Geometry)> {
    if !matches!(node.inputs.len(), 2 | 3) {
        return Err(fail(
            function,
            "Conv requires data, weights, and optional bias",
        ));
    }
    let source = initializer(tensors, node.op, node.inputs[1], dtype, function)?;
    let &[filters, inner, height, width] = source.dims.as_slice() else {
        return Err(unsupported(
            function,
            "Conv requires rank-four OIHW weights",
        ));
    };
    let mut attrs = node.attributes.clone();
    let groups = usize::try_from(integer(&mut attrs, "group", 1, function)?)
        .ok()
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| fail(function, "Conv group must be a positive integer"))?;
    if filters == 0
        || !filters.is_multiple_of(groups.get())
        || inner == 0
        || inner.checked_mul(groups.get()) != Some(channels)
        || height == 0
        || width == 0
    {
        return Err(fail(
            function,
            "Conv weights do not match its input channels and groups",
        ));
    }
    let kernel = [height, width];
    if extents::<2>(&mut attrs, "kernel_shape", false, function)?
        .is_some_and(|declared| declared != kernel)
    {
        return Err(fail(
            function,
            "Conv kernel_shape does not match the weights",
        ));
    }
    let stride = extents::<2>(&mut attrs, "strides", false, function)?.unwrap_or([1; 2]);
    let dilation = extents::<2>(&mut attrs, "dilations", false, function)?.unwrap_or([1; 2]);
    let pad = padding(&mut attrs, spatial, kernel, stride, dilation, function)?;
    no_attributes(attrs, node, function)?;
    let bias = node
        .inputs
        .get(2)
        .filter(|name| !name.is_empty())
        .map(|name| initializer(tensors, node.op, name, dtype, function))
        .transpose()?;
    if bias.is_some_and(|bias| bias.dims.as_slice() != [filters]) {
        return Err(fail(
            function,
            "Conv bias must contain one value per output filter",
        ));
    }
    let spec = conv::Spec {
        kernel,
        stride,
        dilation,
        pad,
        same: false,
        filters,
        has_bias: bias.is_some(),
        groups: (groups.get() > 1).then(|| conv::GroupSpec {
            count: groups,
            channels_per_group: NonZeroUsize::new(inner).expect("admitted channel extent"),
            input_order: conv::InputChannelOrder::Natural,
        }),
    };
    let geometry_error = |error| fail(function, error);
    let [height, width] = spec.output_spatial(spatial).map_err(geometry_error)?;
    let output = Geometry::image([height, width, filters], function)?;
    let shape = spec.weight_shape(channels).map_err(geometry_error)?;
    let count = shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| fail(function, "Conv weight count overflows"))?;
    charge(
        remaining,
        count.checked_add(if bias.is_some() { filters } else { 0 }),
        dtype,
        function,
    )?;
    let index = || {
        (0..count).map(|index| spec.oihw_index(channels, index, conv::InputChannelOrder::Natural))
    };
    let weights = match &source.data {
        NumericStorage::F32(data) => NumericStorage::F32(index().map(|i| data[i]).collect()),
        NumericStorage::F64(data) => NumericStorage::F64(index().map(|i| data[i]).collect()),
        _ => unreachable!("admitted initializer class"),
    };
    let weights =
        Tensor::from_numeric_storage(weights, shape).map_err(|error| fail(function, error))?;
    let bias = bias
        .map(|bias| Tensor::from_numeric_storage(bias.data.clone(), spec.bias_shape()))
        .transpose()
        .map_err(|error| fail(function, error))?;
    Ok((
        Layer::Convolution {
            spec,
            channels,
            weights,
            bias,
        },
        output,
    ))
}

fn pooling(
    node: &read::Node<'_>,
    opset: i64,
    spatial: [usize; 2],
    channels: usize,
    function: &'static str,
) -> BuiltinResult<(Layer, Geometry)> {
    if node.inputs.len() != 1 {
        return Err(fail(function, "pooling requires one input"));
    }
    let average = matches!(node.op, "AveragePool" | "GlobalAveragePool");
    let global = matches!(node.op, "GlobalMaxPool" | "GlobalAveragePool");
    let mut attrs = node.attributes.clone();
    let (kernel, stride, pad, policy) = if global {
        (spatial, [1; 2], [0; 4], pool::WindowPolicy::Full)
    } else {
        let kernel = extents::<2>(&mut attrs, "kernel_shape", false, function)?
            .ok_or_else(|| fail(function, "pooling requires kernel_shape"))?;
        let stride = extents::<2>(&mut attrs, "strides", false, function)?.unwrap_or([1; 2]);
        let ceil_mode = opset >= 10 && integer(&mut attrs, "ceil_mode", 0, function)? != 0;
        if ((!average && opset >= 10) || (average && opset >= 19))
            && extents::<2>(&mut attrs, "dilations", false, function)?.unwrap_or([1; 2]) != [1; 2]
        {
            return Err(unsupported(function, "dilated ONNX pooling is unsupported"));
        }
        if !average && opset >= 8 && integer(&mut attrs, "storage_order", 0, function)? != 0 {
            return Err(unsupported(
                function,
                "only default MaxPool storage_order is supported",
            ));
        }
        let count_pad = if average && opset >= 7 {
            match integer(&mut attrs, "count_include_pad", 0, function)? {
                0 => false,
                1 => true,
                _ => return Err(fail(function, "count_include_pad must be 0 or 1")),
            }
        } else {
            false
        };
        let pad = padding(&mut attrs, spatial, kernel, stride, [1; 2], function)?;
        // ceil_mode keeps a last partial window unless it starts in the end
        // padding: Caffe's rounding, which RunMat pools as ceil-clipped
        // windows over symmetric padding. A max window ignores padding; an
        // average one matches only without padding.
        let policy = if ceil_mode {
            if pad[0] != pad[1] || pad[2] != pad[3] || (average && pad != [0; 4]) {
                return Err(unsupported(
                    function,
                    "ONNX ceil_mode pooling requires symmetric padding, and no padding for AveragePool",
                ));
            }
            pool::WindowPolicy::CeilClipped
        } else if average && !count_pad && pad != [0; 4] {
            pool::WindowPolicy::FullExcludePadding
        } else {
            pool::WindowPolicy::Full
        };
        (kernel, stride, pad, policy)
    };
    no_attributes(attrs, node, function)?;
    let spec = pool::Spec {
        kernel,
        stride,
        pad,
        same: false,
        policy,
        reduction: if average {
            pool::Reduction::Average
        } else {
            pool::Reduction::Maximum
        },
    };
    let [height, width] = spec
        .output_spatial(spatial)
        .map_err(|error| fail(function, error))?;
    Ok((
        Layer::Pooling(spec),
        Geometry::image([height, width, channels], function)?,
    ))
}
