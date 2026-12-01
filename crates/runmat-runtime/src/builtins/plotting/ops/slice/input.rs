use super::*;
use crate::builtins::array::shape::flip::flip_tensor_with;
use crate::builtins::common::tensor::tensor_values_f64;
use runmat_value::NumericDType;
use std::ops::RangeInclusive;

pub(super) struct Input {
    pub axes: [Tensor; 3],
    volume: Tensor,
    descending: [bool; 3],
    pub queries: Vec<Query>,
    pub method: &'static str,
}

impl Input {
    pub(super) fn interpolation_grid(&self) -> BuiltinResult<([Tensor; 3], Tensor)> {
        let mut axes = self.axes.clone();
        let mut volume_dims = Vec::with_capacity(3);
        for (axis, (descending, dim)) in axes
            .iter_mut()
            .zip(self.descending.into_iter().zip([2, 1, 3]))
        {
            if descending {
                *axis = flip_tensor_with("slice", axis.clone(), &[1])?;
                volume_dims.push(dim);
            }
        }
        let volume = flip_tensor_with("slice", self.volume.clone(), &volume_dims)?;
        let [x, y, z] = axes;
        Ok(([y, x, z], volume))
    }
}

pub(super) enum Query {
    Plane { axis: usize, location: f64 },
    Surface([Tensor; 3]),
}

pub(super) fn float_tensor(value: &Value, name: &str) -> BuiltinResult<Tensor> {
    match value {
        Value::Num(value) => Tensor::new(vec![*value], vec![1, 1]).map_err(invalid),
        Value::Tensor(tensor) if matches!(tensor.numeric_dtype(), NumericDType::F32 | NumericDType::F64) => Ok(tensor.clone()),
        _ => Err(invalid(format!("{name} must be a host single or double real array; resident inputs are not implemented"))),
    }
}

fn vector(tensor: &Tensor) -> bool {
    tensor.shape().len() <= 2 && tensor.shape().iter().filter(|&&dim| dim > 1).count() <= 1
}

pub(super) fn parse(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<Input> {
    let mut count = args.len();
    let mut method = "linear";
    if let Some(last) = args.last() {
        if let Some(text) =
            crate::builtins::plotting::style::value_as_string(last).map_err(|source| {
                crate::builtins::plotting::plotting_error_with_source(
                    "slice",
                    "slice method is not valid Unicode",
                    source,
                )
            })?
        {
            method = if text.eq_ignore_ascii_case("linear") {
                "linear"
            } else if text.eq_ignore_ascii_case("nearest") {
                "nearest"
            } else if text.eq_ignore_ascii_case("cubic") {
                "cubic"
            } else {
                return Err(invalid(
                    "slice: interpolation method must be linear, nearest, or cubic",
                ));
            };
            count -= 1;
        }
    }
    let offset = match count {
        4 => 0,
        7 => 3,
        _ => return Err(invalid("slice requires V,xslice,yslice,zslice or X,Y,Z,V,xslice,yslice,zslice, with optional method")),
    };
    let volume = float_tensor(args.get(offset).unwrap(), "V")?;
    if volume.shape().len() != 3 || volume.shape().iter().any(|&dim| dim < 2) {
        return Err(invalid("slice: this host implementation requires at least two samples on each of three volume dimensions"));
    }
    let dimensions = [volume.shape()[1], volume.shape()[0], volume.shape()[2]];
    let mut axes = Vec::with_capacity(3);
    let mut descending = [false; 3];
    for (axis, reverse) in descending.iter_mut().enumerate() {
        let values = if offset == 0 {
            (1..=dimensions[axis]).map(|index| index as f64).collect()
        } else {
            let tensor = float_tensor(args.get(axis).unwrap(), ["X", "Y", "Z"][axis])?;
            let values = tensor_values_f64(&tensor);
            if vector(&tensor) {
                if values.len() != dimensions[axis] {
                    return Err(invalid(
                        "slice: coordinate vector length must match the volume dimension",
                    ));
                }
                values
            } else {
                if tensor.shape() != volume.shape() {
                    return Err(invalid("slice: full coordinate grids must match size(V)"));
                }
                let ny = volume.shape()[0];
                let nx = volume.shape()[1];
                let stride = [ny, 1, ny * nx][axis];
                let compact: Vec<_> = (0..dimensions[axis])
                    .map(|index| values[index * stride])
                    .collect();
                for (index, value) in values.iter().enumerate() {
                    let coordinate = [index / ny % nx, index % ny, index / (ny * nx)][axis];
                    if *value != compact[coordinate] {
                        return Err(invalid(
                            "slice: coordinates must be orthogonally spaced meshgrid grids",
                        ));
                    }
                }
                compact
            }
        };
        *reverse = values.windows(2).all(|pair| pair[1] < pair[0]);
        if values.iter().any(|value| !value.is_finite())
            || (!*reverse && values.windows(2).any(|pair| pair[1] <= pair[0]))
        {
            return Err(invalid(
                "slice: coordinate grids must be finite and strictly monotonic",
            ));
        }
        axes.push(Tensor::new(values, vec![dimensions[axis], 1]).map_err(invalid)?);
    }
    let axes: [Tensor; 3] = axes
        .try_into()
        .map_err(|_| invalid("internal coordinate axis count"))?;
    let query = [
        float_tensor(args.get(offset + 1).unwrap(), "xslice")?,
        float_tensor(args.get(offset + 2).unwrap(), "yslice")?,
        float_tensor(args.get(offset + 3).unwrap(), "zslice")?,
    ];
    let bounds = axes.each_ref().map(axis_bounds);
    let queries = if query.iter().all(vector) {
        let mut selected = Vec::new();
        // Stage in x/y/z order without sorting a caller's locations.
        for (axis, tensor) in query.iter().enumerate() {
            for location in coordinates(tensor) {
                require_in_bounds(location, &bounds[axis])?;
                selected.push(Query::Plane { axis, location });
            }
        }
        if selected.is_empty() {
            return Err(invalid(
                "slice: empty-all-plane geometry is not yet implemented",
            ));
        }
        selected
    } else {
        validate_surface_query(&query, &bounds)?;
        vec![Query::Surface(query)]
    };
    Ok(Input {
        axes,
        volume,
        descending,
        queries,
        method,
    })
}

fn validate_surface_query(
    query: &[Tensor; 3],
    bounds: &[RangeInclusive<f64>; 3],
) -> BuiltinResult<()> {
    let shape = query[0].shape();
    if !matches!(shape, [rows, cols] if *rows >= 2 && *cols >= 2)
        || query[1..].iter().any(|tensor| tensor.shape() != shape)
    {
        return Err(invalid(
            "slice: general surface coordinates must be equal-sized matrices with at least two rows and columns",
        ));
    }
    for (tensor, bounds) in query.iter().zip(bounds) {
        for coordinate in coordinates(tensor) {
            require_in_bounds(coordinate, bounds)?;
        }
    }
    Ok(())
}

fn axis_bounds(axis: &Tensor) -> RangeInclusive<f64> {
    let axis = axis.as_f64_slice().expect("normalized slice sample axis");
    let first = axis[0];
    let last = axis[axis.len() - 1];
    first.min(last)..=first.max(last)
}

fn coordinates(tensor: &Tensor) -> impl Iterator<Item = f64> + '_ {
    // Walk the admitted single or double source directly. Validation does not
    // copy a full query matrix or widen its stored coordinates.
    tensor.as_f64_slice().into_iter().flatten().copied().chain(
        tensor
            .as_f32_slice()
            .into_iter()
            .flatten()
            .copied()
            .map(f64::from),
    )
}

/// A finite location outside the volume is valid: like MATLAB's interp3,
/// its interpolated color data is NaN, so that part of the slice is not
/// drawn. Only nonfinite locations are refused, because they have no
/// surface geometry.
fn require_in_bounds(value: f64, _bounds: &RangeInclusive<f64>) -> BuiltinResult<()> {
    if !value.is_finite() {
        return Err(invalid("slice: slice locations must be finite"));
    }
    Ok(())
}
