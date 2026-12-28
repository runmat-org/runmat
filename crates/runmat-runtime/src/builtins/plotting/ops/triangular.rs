//! Triangular plots reuse line rendering in 2-D and indexed patch geometry in 3-D.
use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::builtins::common::tensor::tensor_values_f64;
use crate::call::{BuiltinArguments, FunctionArgumentView};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

use super::coordinate_admission::CoordinateWork;
use super::op_common::split_leading_axes_arguments;
use super::patch::{numeric_tensor_for_plot, parse_patch_plot, render_patch};

#[runtime_builtin(
    name = "trimesh",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::triangular"
)]
pub async fn trimesh_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    triangle_plot(runtime, args, "trimesh").await
}

#[runtime_builtin(
    name = "trisurf",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::triangular"
)]
pub async fn trisurf_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<f64> {
    triangle_plot(runtime, args, "trisurf").await
}

async fn triangle_plot(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
    name: &'static str,
) -> BuiltinResult<f64> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            format!("{name}: expected at most one output"),
        ));
    }
    let work = CoordinateWork::admit(runtime.as_ref(), name)?;
    let (axes, data) = split_leading_axes_arguments(args.fork(), name)?;
    let planar = name == "trimesh"
        && match data.first() {
            Some(input @ (Value::Struct(_) | Value::Object(_))) => {
                matches!(field(input, "Points"), Some(Value::Tensor(t)) if matches!(t.shape(), [_, 2]))
            }
            _ => data.len() >= 3 && data.get(3).is_none_or(is_text),
        };
    if planar {
        return super::triplot::triplot_builtin(runtime, args).await;
    }
    let mut patch = indexed_patch(data.view(), name)?;
    patch.set_force_3d(true);
    work.check()?;
    work.finish(render_patch(axes, patch, name))
}

fn is_text(value: &Value) -> bool {
    matches!(value, Value::String(_) | Value::CharArray(_))
}

fn field<'a>(input: &'a Value, name: &str) -> Option<&'a Value> {
    match input {
        Value::Object(object) => object.properties().get(name),
        Value::Struct(st) => st.fields.get(name),
        _ => None,
    }
}

fn indexed_patch(
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<runmat_plot::plots::PatchPlot> {
    let invalid = |msg: &str| {
        crate::runtime_error::semantic_error(
            &format!("RunMat:{name}:InvalidArgument"),
            format!("{name}: {msg}"),
        )
    };
    let numeric = |v: &Value| numeric_tensor_for_plot(v.clone(), name);
    let (faces, vertices, z, mut rest) = match args.first() {
        Some(input @ (Value::Struct(_) | Value::Object(_))) => {
            let faces = numeric(
                field(input, "ConnectivityList")
                    .ok_or_else(|| invalid("expected ConnectivityList"))?,
            )?;
            let points =
                numeric(field(input, "Points").ok_or_else(|| invalid("expected Points"))?)?;
            let &[rows, 3] = points.shape() else {
                return Err(invalid("Points must have three columns"));
            };
            let z = Tensor::new(
                tensor_values_f64(&points)[2 * rows..].to_vec(),
                vec![rows, 1],
            )
            .map_err(|e| invalid(&e))?;
            (faces, points, z, args.range(1..)?)
        }
        _ if args.len() >= 4 => {
            let faces = numeric(&args[0])?;
            let x = numeric(&args[1])?;
            let y = numeric(&args[2])?;
            let z = numeric(&args[3])?;
            let n = z.len();
            if n == 0
                || x.len() != n
                || y.len() != n
                || [&x, &y, &z].iter().any(|t| t.shape().len() > 2)
            {
                return Err(invalid(
                    "X, Y and Z must be nonempty vectors or matrices with equal numbers of points",
                ));
            }
            let mut xyz = tensor_values_f64(&x);
            xyz.extend(tensor_values_f64(&y));
            xyz.extend(tensor_values_f64(&z));
            let vertices = Tensor::new(xyz, vec![n, 3]).map_err(|e| invalid(&e))?;
            (faces, vertices, z, args.range(4..)?)
        }
        _ => return Err(invalid("expected a triangulation or T, X, Y and Z")),
    };
    let &[rows, 3] = faces.shape() else {
        return Err(invalid("T must be an M-by-3 matrix"));
    };
    // Patch permits NaN padding and normalizes repeated indices. A triangle
    // must retain all three corners, even in a multi-face input.
    let indices = tensor_values_f64(&faces);
    for row in 0..rows {
        let [a, b, c] = [indices[row], indices[row + rows], indices[row + 2 * rows]];
        if a == b || b == c || c == a || [a, b, c].iter().any(|i| !i.is_finite()) {
            return Err(invalid(
                "each triangle must have three distinct finite indices",
            ));
        }
    }

    let n = z.len();
    let colors = if let Some((c, tail)) = rest.split_first().filter(|(c, _)| !is_text(c)) {
        rest = tail;
        numeric(c)?
    } else {
        z
    };
    if colors.len() != n || colors.shape().len() > 2 {
        return Err(invalid("expected one color index per vertex"));
    }
    let colors = colors.reshape(vec![n, 1]).map_err(|e| invalid(&e))?;
    let mut props = vec![
        Value::string("Faces"),
        Value::Tensor(faces),
        Value::string("Vertices"),
        Value::Tensor(vertices),
        Value::string("FaceVertexCData"),
        Value::Tensor(colors),
    ];
    if name == "trimesh" {
        props.extend([
            Value::string("FaceColor"),
            Value::string("none"),
            Value::string("EdgeColor"),
            Value::string("flat"),
        ]);
    }
    for pair in rest.chunks_exact(2) {
        if ["faces", "vertices", "xdata", "ydata", "zdata"]
            .iter()
            .any(|k| super::style::value_text_equals_ascii(&pair[0], k, true))
        {
            return Err(invalid(
                "positional triangle geometry cannot be replaced by a property",
            ));
        }
    }
    props.extend(rest.iter().cloned());
    parse_patch_plot(props).map_err(|e| invalid(&e.message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::plotting::get::get_builtin;
    use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
    use crate::builtins::plotting::{clear_figure, reset_hold_state_for_run};
    use futures::executor::block_on;

    #[test]
    fn triangle_plots_retain_indexed_geometry_and_distinguish_planar_lines() {
        let _guard = lock_plot_registry();
        ensure_plot_test_env();
        reset_hold_state_for_run();
        let _ = clear_figure(None);
        let row =
            |values: [f64; 3]| Value::Tensor(Tensor::new(values.to_vec(), vec![1, 3]).unwrap());
        let mut args = vec![row([1., 2., 3.]), row([0., 1., 0.]), row([0., 0., 1.])];
        let get =
            |h, key: &str| get_builtin(vec![Value::Num(h), Value::String(key.into())]).unwrap();
        let line = block_on(trimesh_builtin(None, builtin_arguments(args.clone()))).unwrap();
        assert_eq!(get(line, "Type"), Value::string("line"));
        args.push(row([3., 4., 5.]));
        let patch = block_on(trisurf_builtin(None, builtin_arguments(args.clone()))).unwrap();
        assert_eq!(get(patch, "Type"), Value::string("patch"));
        assert_eq!(get(patch, "Faces"), args[0]);
        assert_eq!(
            get(patch, "Vertices"),
            Value::Tensor(
                Tensor::new(vec![0., 1., 0., 0., 0., 1., 3., 4., 5.], vec![3, 3]).unwrap()
            )
        );
        let mut tri = runmat_value::UnboundedStructValueBuilder::new();
        tri.insert("ConnectivityList", args[0].clone());
        tri.insert("Points", get(patch, "Vertices"));
        let colored = block_on(trisurf_builtin(
            None,
            builtin_arguments(vec![Value::Struct(tri.finish()), row([9., 7., 8.])]),
        ))
        .unwrap();
        assert_eq!(
            get(colored, "FaceVertexCData"),
            Value::Tensor(Tensor::new(vec![9., 7., 8.], vec![3, 1]).unwrap())
        );
        args.extend([
            row([7., 8., 9.]),
            Value::string("LineWidth"),
            Value::Num(2.),
        ]);
        let mesh = block_on(trimesh_builtin(None, builtin_arguments(args.clone()))).unwrap();
        assert_eq!(get(mesh, "EdgeColor"), Value::string("flat"));
        assert_eq!(get(mesh, "LineWidth"), Value::Num(2.));
        assert_eq!(
            get(mesh, "FaceVertexCData"),
            Value::Tensor(Tensor::new(vec![7., 8., 9.], vec![3, 1]).unwrap())
        );
        for indices in [
            [1., 2., 4.],
            [1., 2., 2.],
            [1., 2., f64::NAN],
            [1., 2., 2.5],
        ] {
            args[0] = row(indices);
            assert!(block_on(trisurf_builtin(None, builtin_arguments(args.clone()))).is_err());
        }
        assert_eq!(get(mesh, "Type"), Value::string("patch"));
    }
}
