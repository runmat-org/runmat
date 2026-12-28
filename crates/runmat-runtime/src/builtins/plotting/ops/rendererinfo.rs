//! Inspect an existing render context. A query must never create a device or a figure.
use super::{
    coordinate_admission::CoordinateWork,
    properties::{resolve_plot_handle, PlotHandle},
};
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult};
use runmat_builtins::RENDERERINFO_CATALOG_ENTRY;
use runmat_macros::runtime_builtin;
use runmat_types::standard;
use runmat_value::{CharArray, StructArray, StructValue, UnboundedStructValueBuilder, Value};

const NAME: &str = "rendererinfo";
fn invalid() -> crate::RuntimeError {
    crate::build_runtime_error("rendererinfo: expected live axes or standalone visualizations")
        .with_builtin(NAME)
        .with_identifier("RunMat:rendererinfo:InvalidArgument")
        .build()
}

fn target(v: &Value) -> BuiltinResult<()> {
    let chart = |c| {
        c == standard::GRAPHICS_HEATMAP
            || c == standard::GRAPHICS_CONFUSION_MATRIX
            || c == standard::GRAPHICS_WORD_CLOUD
            || c == standard::GRAPHICS_STACKED_LINE
    };
    let valid = match v {
        Value::HandleObject(h) => {
            [
                standard::AXES,
                standard::UI_AXES,
                standard::GRAPHICS_HEATMAP,
                standard::GRAPHICS_CONFUSION_MATRIX,
                standard::GRAPHICS_WORD_CLOUD,
                standard::GRAPHICS_STACKED_LINE,
            ]
            .iter()
            .any(|&c| h.class_name.is(c))
                && super::isgraphics::graphics_handle_valid(v, None, NAME)
        }
        _ => match resolve_plot_handle(v, NAME).map_err(|_| invalid())? {
            PlotHandle::Axes(..) => true,
            PlotHandle::PlotChild(_, child) => chart(child.class_identity()),
            _ => false,
        },
    };
    if !valid {
        return Err(invalid());
    }
    Ok(())
}

fn information() -> StructValue {
    let ctx = runmat_plot::context::shared_plot_render_context();
    let adapter = ctx.as_ref().map(|c| &c.adapter_info);
    let chars = |s: &str| Value::CharArray(CharArray::new_row(s));
    let mut info = UnboundedStructValueBuilder::new();
    let renderer = adapter
        .map(|a| format!("wgpu ({:?})", a.backend))
        .unwrap_or_else(|| "runmat-plot".to_owned());
    info.insert("GraphicsRenderer", chars(&renderer));
    // wgpu provides a vendor identifier, not a vendor name. Keep unknown
    // strings empty and expose the identifier under Details.
    info.insert("Vendor", chars(""));
    info.insert(
        "Version",
        chars(adapter.map_or("", |a| a.driver_info.as_str())),
    );
    info.insert(
        "RendererDevice",
        chars(adapter.map_or("", |a| a.name.as_str())),
    );
    let mut details = UnboundedStructValueBuilder::new();
    if let Some(context) = ctx {
        let adapter = context.adapter_info;
        details.insert("Driver", chars(&adapter.driver));
        details.insert("VendorID", Value::Num(f64::from(adapter.vendor)));
        details.insert("DeviceType", chars(&format!("{:?}", adapter.device_type)));
        details.insert(
            "MaxTextureSize",
            Value::Num(f64::from(context.limits.max_texture_dimension_2d)),
        );
    }
    info.insert("Details", Value::Struct(details.finish()));
    info.finish()
}

#[runtime_builtin(
    name = "rendererinfo",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::rendererinfo"
)]
pub fn rendererinfo_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let _scope = runtime.as_ref().map(|r| r.enter());
    let desc = RENDERERINFO_CATALOG_ENTRY.descriptor;
    crate::output_count::validate_fixed_outputs(desc, &desc.errors[1], NAME)?;
    let work = CoordinateWork::admit(runtime.as_ref(), NAME)?;
    if !desc.accepts_input_count(args.len()) {
        return Err(invalid());
    }
    let n = match args.first() {
        None => 1,
        Some(Value::ObjectArray(a)) => {
            for v in a.data() {
                target(v)?;
            }
            a.data().len()
        }
        Some(Value::Tensor(t)) => {
            for id in t.materialize_f64() {
                target(&Value::Num(id))?;
            }
            t.len()
        }
        Some(v) => {
            target(v)?;
            1
        }
    };
    let info = information();
    work.finish(if n == 1 {
        Ok(Value::Struct(info))
    } else {
        StructArray::new(vec![info; n], vec![1, n])
            .map(Value::StructArray)
            .map_err(|_| invalid())
    })
}
