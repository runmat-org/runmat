use futures::executor::block_on;
use runmat_accelerate_api::GpuTensorHandle;
use runmat_plot::plots::NumericPlotData;
use runmat_value::{Tensor, Value};

use crate::builtins::common::{map_control_flow_with_builtin, tensor};
use crate::BuiltinResult;

use super::plotting_error;

#[cfg(test)]
type NumericTriplet = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Default error message when no plotting backend is available.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) use crate::plotting_hooks::PLOTTING_UNAVAILABLE_MESSAGE as ERR_PLOTTING_UNAVAILABLE;

pub fn numeric_vector(tensor: Tensor) -> Vec<f64> {
    tensor::tensor_values_f64(&tensor)
}

pub fn numeric_pair(
    x: Tensor,
    y: Tensor,
    name: &'static str,
) -> BuiltinResult<(Vec<f64>, Vec<f64>)> {
    let x_vec = numeric_vector(x);
    let y_vec = numeric_vector(y);
    if x_vec.len() != y_vec.len() {
        return Err(plotting_error(
            name,
            format!("{name}: X and Y inputs must have the same number of elements"),
        ));
    }
    Ok((x_vec, y_vec))
}

pub fn numeric_plot_data(tensor: Tensor) -> BuiltinResult<NumericPlotData> {
    let shape = tensor.shape().to_vec();
    let storage = tensor
        .into_numeric_storage()
        .map_err(|err| plotting_error("plotting", err))?;
    NumericPlotData::new(storage, shape).map_err(|err| plotting_error("plotting", err))
}

pub fn numeric_plot_data_value(data: &NumericPlotData, name: &'static str) -> BuiltinResult<Value> {
    Tensor::from_numeric_storage(data.storage().clone(), data.shape().to_vec())
        .map(Value::Tensor)
        .map_err(|err| plotting_error(name, err))
}

pub fn numeric_plot_data_pair(
    x: Tensor,
    y: Tensor,
    name: &'static str,
) -> BuiltinResult<(NumericPlotData, NumericPlotData)> {
    if x.len() != y.len() {
        return Err(plotting_error(
            name,
            format!("{name}: X and Y inputs must have the same number of elements"),
        ));
    }
    Ok((numeric_plot_data(x)?, numeric_plot_data(y)?))
}

pub fn numeric_plot_data_triplet(
    x: Tensor,
    y: Tensor,
    z: Tensor,
    name: &'static str,
) -> BuiltinResult<(NumericPlotData, NumericPlotData, NumericPlotData)> {
    if x.len() != y.len() || x.len() != z.len() {
        return Err(plotting_error(
            name,
            format!("{name}: X, Y, and Z inputs must have the same number of elements"),
        ));
    }
    Ok((
        numeric_plot_data(x)?,
        numeric_plot_data(y)?,
        numeric_plot_data(z)?,
    ))
}

#[cfg(test)]
pub fn numeric_triplet(
    x: Tensor,
    y: Tensor,
    z: Tensor,
    name: &'static str,
) -> BuiltinResult<NumericTriplet> {
    let (x_vec, y_vec) = numeric_pair(x, y, name)?;
    let z_vec = numeric_vector(z);
    if z_vec.len() != x_vec.len() {
        return Err(plotting_error(
            name,
            format!("{name}: X, Y, and Z inputs must have the same number of elements"),
        ));
    }
    Ok((x_vec, y_vec, z_vec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::IntegerStorage;

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn host_surface_geometry_preserves_rank_zero_and_rank_one_policy() {
        let scalar = Tensor::new(vec![7.0], Vec::new()).unwrap();
        assert_eq!(surface_matrix_dimensions(&scalar), (0, 0));
        assert!(SurfaceDataInput::Host(scalar.clone())
            .grid_shape("surf")
            .is_err());
        assert!(tensor_to_surface_grid_matlab_xy(scalar, 1, 1, "surf").is_err());

        let vector = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        assert_eq!(
            SurfaceDataInput::Host(vector.clone())
                .grid_shape("surf")
                .unwrap(),
            (1, 3)
        );
        assert_eq!(
            tensor_to_surface_grid_matlab_xy(vector, 1, 3, "surf").unwrap(),
            vec![vec![1.0], vec![2.0], vec![3.0]]
        );
    }

    #[test]
    fn numeric_pair_accepts_matching_numel_vectors_with_different_shapes() {
        let row = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).unwrap();
        let column = Tensor::new(vec![10.0, 20.0, 30.0, 40.0], vec![4, 1]).unwrap();

        let (x, y) = numeric_pair(row, column, "plot").expect("matching numel vectors");

        assert_eq!(x, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(y, vec![10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn numeric_triplet_reads_typed_integer_storage_at_plot_boundary() {
        let large = 9_007_199_254_740_993_u64;
        let x = Tensor::new_integer(IntegerStorage::U64(vec![large, large + 1]), vec![1, 2])
            .expect("x");
        let y = Tensor::new_integer(IntegerStorage::I64(vec![-3, 4]), vec![1, 2]).expect("y");
        let z = Tensor::new_integer(IntegerStorage::U16(vec![5, 6]), vec![1, 2]).expect("z");

        let (x, y, z) = numeric_triplet(x, y, z, "plot3").expect("triplet");

        assert_eq!(x, vec![large as f64, (large + 1) as f64]);
        assert_eq!(y, vec![-3.0, 4.0]);
        assert_eq!(z, vec![5.0, 6.0]);
    }
}

pub fn value_as_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Num(v) => Some(*v),
        Value::Int(int_val) => Some(int_val.to_f64()),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::Tensor(tensor) => tensor::tensor_values_f64(tensor).first().copied(),
        Value::CharArray(chars) => {
            // Treat character arrays as numeric strings when possible.
            let mut units = chars.data().iter().map(|u| u.raw());
            while units
                .clone()
                .next()
                .is_some_and(|u| char::from_u32(u32::from(u)).is_some_and(char::is_whitespace))
            {
                units.next();
            }
            while units
                .clone()
                .next_back()
                .is_some_and(|u| char::from_u32(u32::from(u)).is_some_and(char::is_whitespace))
            {
                units.next_back();
            }
            if units.clone().any(|u| u > 127) {
                return None;
            }
            let text: String = units.map(|u| char::from(u as u8)).collect();
            text.parse::<f64>().ok()
        }
        Value::String(runmat_value::StringElement::Text(s)) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

/// Helper that wraps either a host-resident tensor or a gpuArray when plotting surfaces.
#[derive(Clone)]
pub enum SurfaceDataInput {
    Host(Tensor),
    Gpu(GpuTensorHandle),
}

/// Projects host surface data into its row-by-column grid layout.
/// Rank-one inputs form one row; rank-zero inputs have no grid extent.
pub(super) fn surface_matrix_dimensions(tensor: &Tensor) -> (usize, usize) {
    match tensor.shape() {
        [] => (0, 0),
        [columns] => (1, *columns),
        [rows, columns, ..] => (*rows, *columns),
    }
}

impl SurfaceDataInput {
    pub fn from_value(value: Value, context: &'static str) -> BuiltinResult<Self> {
        match value {
            Value::GpuTensor(handle) => Ok(Self::Gpu(handle)),
            other => {
                let tensor = tensor::value_into_tensor_for(context, other)
                    .map_err(|e| plotting_error(context, format!("{context}: {e}")))?;
                Ok(Self::Host(tensor))
            }
        }
    }

    pub fn gpu_handle(&self) -> Option<&GpuTensorHandle> {
        match self {
            Self::Gpu(handle) => Some(handle),
            Self::Host(_) => None,
        }
    }

    pub fn into_tensor(self, context: &'static str) -> BuiltinResult<Tensor> {
        match self {
            Self::Host(tensor) => Ok(tensor),
            Self::Gpu(handle) => gather_tensor_from_gpu(handle, context),
        }
    }

    pub fn grid_shape(&self, context: &'static str) -> BuiltinResult<(usize, usize)> {
        match self {
            Self::Host(tensor) => {
                let (rows, cols) = surface_matrix_dimensions(tensor);
                if rows == 0 || cols == 0 {
                    Err(plotting_error(
                        context,
                        format!("{context}: Z must contain at least a 2-D grid"),
                    ))
                } else {
                    Ok((rows, cols))
                }
            }
            Self::Gpu(handle) => {
                if handle.shape().len() < 2 {
                    return Err(plotting_error(
                        context,
                        format!(
                            "{context}: gpuArray inputs must be 2-D (got shape {:?})",
                            handle.shape()
                        ),
                    ));
                }
                let rows = handle.shape()[0];
                let cols = handle.shape()[1];
                if rows == 0 || cols == 0 {
                    Err(plotting_error(
                        context,
                        format!("{context}: Z must contain at least a 2-D grid"),
                    ))
                } else {
                    Ok((rows, cols))
                }
            }
        }
    }
}

pub async fn gather_tensor_from_gpu_async(
    handle: GpuTensorHandle,
    context: &'static str,
) -> BuiltinResult<Tensor> {
    let value = Value::GpuTensor(handle);
    let gathered = crate::gather_if_needed_async(&value)
        .await
        .map_err(|flow| map_control_flow_with_builtin(flow, context))?;
    tensor::value_into_tensor_for(context, gathered)
        .map_err(|e| plotting_error(context, format!("{context}: {e}")))
}

pub fn gather_tensor_from_gpu(
    handle: GpuTensorHandle,
    context: &'static str,
) -> BuiltinResult<Tensor> {
    block_on(gather_tensor_from_gpu_async(handle, context))
}

/// Convert a MATLAB surface matrix Z (rows x cols) into the plot grid layout expected by
/// `SurfacePlot::new(x_axis, y_axis, z_grid)` where x indexes columns and y indexes rows.
pub fn tensor_to_surface_grid_matlab_xy(
    z: Tensor,
    rows: usize,
    cols: usize,
    context: &'static str,
) -> BuiltinResult<Vec<Vec<f64>>> {
    let expected_len = rows
        .checked_mul(cols)
        .ok_or_else(|| plotting_error(context, format!("{context}: grid dimensions overflowed")))?;
    let z_data = tensor::tensor_values_f64(&z);
    if surface_matrix_dimensions(&z) != (rows, cols) || z_data.len() != expected_len {
        return Err(plotting_error(
            context,
            format!("{context}: Z must have shape {rows}x{cols} to match X({cols}) and Y({rows})"),
        ));
    }

    let mut grid = vec![vec![0.0; rows]; cols];
    for (x_col, x_col_values) in grid.iter_mut().enumerate() {
        for (y_row, cell) in x_col_values.iter_mut().enumerate() {
            let idx = y_row + rows * x_col;
            *cell = z_data[idx];
        }
    }
    Ok(grid)
}

#[cfg(test)]
pub fn default_figure(title: &str, x_label: &str, y_label: &str) -> runmat_plot::plots::Figure {
    runmat_plot::plots::Figure::new()
        .with_title(title)
        .with_labels(x_label, y_label)
        .with_grid(true)
}
