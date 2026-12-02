//! Volume slices use canonical meshgrid, interpolation and graphics owners.
use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::builtins::plotting::op_common::axes_target::prepare_axes_call;
use crate::builtins::plotting::state::{PlotRenderOptions, PreparedPlotTarget};
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::SurfacePlot;
use runmat_value::{CellArray, Tensor, Value};

#[path = "slice/input.rs"]
mod input;
#[cfg(test)]
#[path = "slice/tests.rs"]
mod tests;

fn invalid(message: impl Into<String>) -> RuntimeError {
    crate::builtins::plotting::plotting_error("slice", message)
}

#[runtime_builtin(
    name = "slice",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::slice"
)]
pub async fn slice_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    slice_with_runtime(runtime.as_ref(), args)
        .await
        .map_err(crate::builtins::plotting::coordinate_admission::terminal)
}

async fn slice_with_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::SLICE_DESCRIPTOR,
        &runmat_builtins::SLICE_ERROR_TOO_MANY_OUTPUTS,
        "slice",
        runtime,
    )?;
    let requested = crate::output_count::current_output_count_in(runtime);
    let work = CoordinateWork::admit(runtime, "slice")?;
    if args.first().is_some_and(|value| match value {
        Value::Int(_) => true,
        Value::Tensor(tensor) => !matches!(
            tensor.numeric_dtype(),
            runmat_value::NumericDType::F32 | runmat_value::NumericDType::F64
        ),
        _ => false,
    }) {
        return Err(invalid("slice accepts single/double data and an optional axes object; integer axes aliases are not supported"));
    }
    let (target, args) = prepare_axes_call(runtime, "slice", args.view())?;
    let parsed = input::parse(args)?;
    // MATLAB's slice returns one Surface per plane as a column, x planes
    // first, then y, then z, each in the caller's order.
    let count = parsed.queries.len();
    if count == 0 {
        // MATLAB's slice with xslice, yslice and zslice all empty draws no
        // plane and returns []. The target is still resolved so an invalid
        // or deleted axes argument reports the same error as other calls.
        target.resolve("slice")?;
        work.check()?;
        let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).map_err(invalid)?);
        return RootedValue::new(empty).map_err(|source| source.into_runtime_error());
    }

    // Sample the original query geometry with the canonical increasing ndgrid.
    // The interpolant axes follow V's row, column and page order: Y, X, Z.
    work.check()?;
    let (axes_ndgrid, volume) = parsed.interpolation_grid()?;
    work.check()?;
    let grid = CellArray::new(axes_ndgrid.into_iter().map(Value::Tensor).collect(), 1, 3)
        .map_err(invalid)?;
    let interpolant_args = [
        Value::Cell(grid),
        Value::Tensor(volume),
        Value::from(parsed.method),
        Value::from("none"),
    ];
    let interpolant = call("griddedInterpolant", &interpolant_args, runtime).await?;
    work.check()?;
    let mut surfaces = Vec::with_capacity(count);
    for query in parsed.queries {
        // Caller's matrices were checked at ingress. Plane matrices use
        // only validated axis samples and the selected in-grid location.
        let query = query_grid(query, &parsed.axes, runtime, &work).await?;
        work.check()?;
        surfaces.push(interpolate_surface(query, &interpolant, runtime, &work).await?);
    }
    // All planes, interpolation and native outputs are prepared before one
    // selected transaction. A late invalid plane cannot publish an early one.
    let target =
        PreparedPlotTarget::prepare(target.resolve("slice")?, false).map_err(|source| {
            crate::builtins::plotting::plotting_error_with_source(
                "slice",
                "slice axes changed",
                source,
            )
        })?;
    // The count-by-1 carrier is the assigned output: x, then y, then z planes.
    let batch = target.prepare_surfaces(runtime, "slice", surfaces, vec![count, 1])?;
    work.finish(batch.render_checked(PlotRenderOptions::default(), || {
        work.check()?;
        if crate::output_count::current_output_count_in(runtime) != requested {
            return Err(invalid("slice output request changed during preparation"));
        }
        Ok(())
    }))
}

async fn query_grid(
    query: input::Query,
    axes: &[Tensor; 3],
    runtime: Option<&crate::context::RuntimeContext>,
    work: &CoordinateWork<'_>,
) -> BuiltinResult<[Tensor; 3]> {
    match query {
        input::Query::Surface(query) => Ok(query),
        input::Query::Plane { axis, location } => {
            let mut axes = (*axes).clone().map(Value::Tensor);
            axes[axis] = Value::Num(location);
            let arguments = crate::call::BuiltinArguments::from_borrowed(&axes, runtime)?;
            let grid =
                crate::builtins::array::creation::meshgrid::evaluate(arguments.view()).await?;
            work.check()?;
            let values = [
                grid.first().await?,
                grid.second().await?,
                grid.third().await?,
            ];
            let mut query = Vec::with_capacity(3);
            for value in values {
                let tensor = input::float_tensor(&value, "slice coordinate")?;
                let shape = tensor
                    .shape()
                    .iter()
                    .copied()
                    .filter(|&dim| dim != 1)
                    .collect();
                query.push(tensor.reshape(shape).map_err(invalid)?);
            }
            query
                .try_into()
                .map_err(|_| invalid("internal query coordinate count"))
        }
    }
}

async fn interpolate_surface(
    query: [Tensor; 3],
    interpolant: &RootedValue,
    runtime: Option<&crate::context::RuntimeContext>,
    work: &CoordinateWork<'_>,
) -> BuiltinResult<SurfacePlot> {
    use crate::object::indexing::{
        ObjectIndexComponent, ObjectIndexSelector, ObjectSubscript, ObjectSubscriptPath,
    };
    let components = [1, 0, 2]
        .into_iter()
        .map(|axis| ObjectIndexComponent::Value(Value::Tensor(query[axis].clone())))
        .collect();
    let subscript = ObjectSubscriptPath::new(vec![ObjectSubscript::parentheses(
        ObjectIndexSelector::IndexValues {
            components: runmat_value::ExactArrayStorage::shared_unbounded(components),
        },
    )])?
    .to_standard_substruct_value()?;
    let color = call(
        "griddedInterpolant.subsref",
        &[interpolant.value().clone(), subscript],
        runtime,
    )
    .await?;
    work.check()?;
    let color = input::float_tensor(color.value(), "interpolated volume")?;
    let [x, y, z] = query;
    let [rows, cols] = x.shape() else {
        return Err(invalid("slice: expected a two-dimensional query surface"));
    };
    let (rows, cols) = (*rows, *cols);
    if color.shape() != x.shape() {
        return Err(invalid(
            "slice: interpolated color data must match the query surface shape",
        ));
    }
    use crate::builtins::plotting::common::tensor_to_surface_grid_matlab_xy;
    let mut surface = SurfacePlot::from_coordinate_grids(
        tensor_to_surface_grid_matlab_xy(x.clone(), rows, cols, "slice")?,
        tensor_to_surface_grid_matlab_xy(y.clone(), rows, cols, "slice")?,
        tensor_to_surface_grid_matlab_xy(z.clone(), rows, cols, "slice")?,
    )
    .map_err(invalid)?;
    use crate::builtins::plotting::mesh::numeric_plot_data_from_tensor;
    surface.set_source_data(
        Some(numeric_plot_data_from_tensor(&x)),
        Some(numeric_plot_data_from_tensor(&y)),
        Some(numeric_plot_data_from_tensor(&z)),
    );
    surface
        .set_color_source(numeric_plot_data_from_tensor(&color))
        .map_err(invalid)?;
    work.check()?;
    Ok(surface)
}

async fn call(
    name: &str,
    values: &[Value],
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let args = crate::call::BuiltinArguments::from_borrowed(values, runtime)?;
    crate::dispatcher::call_retained_builtin_single(name, args, runtime).await
}
