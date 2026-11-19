use super::*;
use crate::builtins::common::tensor::tensor_values_f64;
use runmat_value::NumericDType;

pub(super) struct Input {
    pub axes: [Tensor; 3],
    pub volume: Tensor,
    pub queries: Vec<Query>,
    pub method: &'static str,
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
                return Err(invalid(
                    "slice: cubic volume interpolation is not implemented",
                ));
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
    for axis in 0..3 {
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
        if values.iter().any(|value| !value.is_finite())
            || values.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return Err(invalid(
                "slice: only finite strictly increasing coordinate grids are implemented",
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
    let queries = if query.iter().all(vector) {
        let mut selected = Vec::new();
        for (axis, tensor) in query.iter().enumerate() {
            let grid = tensor_values_f64(&axes[axis]);
            for location in tensor_values_f64(tensor) {
                if !location.is_finite() || location < grid[0] || location > grid[grid.len() - 1] {
                    return Err(invalid(
                        "slice: out-of-range or nonfinite slice locations are not yet implemented",
                    ));
                }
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
        if query
            .iter()
            .any(|tensor| tensor.shape().len() != 2 || tensor.shape() != query[0].shape())
        {
            return Err(invalid(
                "slice: general surface coordinates must be equal-sized matrices",
            ));
        }
        vec![Query::Surface(query)]
    };
    Ok(Input {
        axes,
        volume,
        queries,
        method,
    })
}

pub(super) fn validate_query(query: &[Tensor; 3], axes: &[Tensor; 3]) -> BuiltinResult<()> {
    for (tensor, axis) in query.iter().zip(axes) {
        let axis = tensor_values_f64(axis);
        if tensor.shape().len() != 2 || tensor.shape().iter().any(|&dim| dim < 2) {
            return Err(invalid(
                "slice: surface coordinates must have at least two rows and columns",
            ));
        }
        if tensor_values_f64(tensor)
            .iter()
            .any(|value| !value.is_finite() || *value < axis[0] || *value > axis[axis.len() - 1])
        {
            return Err(invalid(
                "slice: out-of-range or nonfinite slice locations are not yet implemented",
            ));
        }
    }
    Ok(())
}
