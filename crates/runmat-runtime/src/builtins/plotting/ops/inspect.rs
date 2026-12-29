//! `inspect` asks the selected application host to show its Property
//! Inspector for graphics objects. The runtime keeps the inspected objects so
//! the host can apply edits to them with
//! `RuntimeContext::apply_property_inspector_edit`.
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Weak as SessionWeak;

use runmat_value::{StructValue, Value};

use crate::context::{
    property_inspector_unavailable, request_property_inspector, PropertyInspectorRequest,
    PropertyInspectorRow, RuntimeContext,
};
use crate::execution::RootedValue;
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};

#[cfg(test)]
#[path = "inspect/tests.rs"]
mod tests;

const NAME: &str = "inspect";

/// Properties the inspector shows but never edits: identity and hierarchy.
const READ_ONLY: &[&str] = &[
    "Type",
    "Children",
    "Parent",
    "BeingDeleted",
    "Number",
    "Handle",
];

/// Properties whose values are graphics objects. The inspector describes
/// them by size and class ("1×1 Axes", "0×0 GraphicsPlaceholder") and does
/// not edit them as text.
const HANDLE_VALUED: &[&str] = &[
    "Children",
    "Parent",
    "CurrentAxes",
    "CurrentObject",
    "CurrentFigure",
    "Figure",
    "Title",
    "Subtitle",
    "SGTitle",
    "XLabel",
    "YLabel",
    "ZLabel",
    "Legend",
    "Colorbar",
    "XAxis",
    "YAxis",
    "ZAxis",
    "ContextMenu",
    "UIContextMenu",
    "Toolbar",
];

fn read_only(name: &str) -> bool {
    READ_ONLY.contains(&name) || HANDLE_VALUED.contains(&name)
}

/// Graphics-object descriptions for one object's handle-valued properties.
type HandleText = HashMap<String, String>;

struct Inspected {
    session: SessionWeak<()>,
    objects: RootedValue,
}

thread_local! {
    static INSPECTED: RefCell<Option<Inspected>> = const { RefCell::new(None) };
}

fn error(identifier: &str, message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(format!("{NAME}: {}", message.into()))
        .with_builtin(NAME)
        .with_identifier(identifier)
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

fn invalid_object() -> RuntimeError {
    error("RunMat:inspect:InvalidObject", "Invalid or deleted object.")
}

#[runmat_macros::runtime_builtin(
    name = "inspect",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::plotting::inspect"
)]
pub async fn inspect_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime.as_ref();
    if crate::output_count::current_output_count_in(runtime).is_some_and(|count| count > 0) {
        return Err(error(
            "RunMat:inspect:TooManyOutputs",
            "inspect returns no outputs",
        ));
    }
    if args.len() > 1 {
        return Err(error(
            "RunMat:inspect:InvalidArgument",
            "expected no argument, graphics objects, or '-close'",
        ));
    }
    let runtime = runtime.ok_or_else(property_inspector_unavailable)?;
    if let Some(text) = args.first().and_then(close_text) {
        if text != "-close" {
            return Err(error(
                "RunMat:inspect:InvalidArgument",
                format!("unknown option '{text}'; use inspect -close"),
            ));
        }
        request_property_inspector(runtime, Rc::new(PropertyInspectorRequest::Close)).await?;
        clear();
        return Ok(Value::output_list(Vec::new()));
    }
    let objects = match args.first() {
        Some(value) => Some(value.clone()),
        // inspect with no argument shows the current Figure, if one exists.
        None => crate::builtins::plotting::state::current_figure_handle_if_exists()
            .map(|handle| Value::Num(handle.as_u32() as f64)),
    };
    let request = match &objects {
        Some(objects) => {
            require_live(runtime, objects).await?;
            let (types, properties) = snapshot(runtime, objects).await?;
            PropertyInspectorRequest::Open { types, properties }
        }
        None => PropertyInspectorRequest::Open {
            types: Vec::new(),
            properties: Vec::new(),
        },
    };
    request_property_inspector(runtime, Rc::new(request)).await?;
    match objects {
        Some(objects) => {
            let objects = RootedValue::new(objects).map_err(|e| e.into_runtime_error())?;
            INSPECTED.with(|slot| {
                slot.replace(Some(Inspected {
                    session: runtime.session_lease(),
                    objects,
                }))
            });
        }
        None => clear(),
    }
    Ok(Value::output_list(Vec::new()))
}

fn clear() {
    INSPECTED.with(|slot| slot.replace(None));
}

fn close_text(value: &Value) -> Option<String> {
    match value {
        Value::CharArray(chars) if chars.rows <= 1 => {
            runmat_value::decode_utf16_code_units(chars.data()).ok()
        }
        Value::String(runmat_value::StringElement::Text(text)) => Some(text.to_string()),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.data()[0].text_ref().map(|text| text.to_string())
        }
        _ => None,
    }
}

async fn call(runtime: &RuntimeContext, name: &str, values: &[Value]) -> BuiltinResult<Value> {
    let args = crate::call::BuiltinArguments::from_borrowed(values, Some(runtime))?;
    let output = crate::dispatcher::call_retained_builtin_single(name, args, Some(runtime)).await?;
    Ok(output.value().clone())
}

/// Every element must be a live graphics object; a deleted or foreign
/// handle refuses the whole request before the host is asked.
async fn require_live(runtime: &RuntimeContext, objects: &Value) -> BuiltinResult<()> {
    let live = call(runtime, "isgraphics", std::slice::from_ref(objects))
        .await
        .map_err(|_| invalid_object())?;
    let all = match &live {
        Value::Bool(value) => *value,
        Value::LogicalArray(array) => !array.data.is_empty() && array.data.iter().all(|v| *v != 0),
        _ => false,
    };
    if all {
        Ok(())
    } else {
        Err(invalid_object())
    }
}

/// Read every property of each object with `get` and keep the properties
/// all objects share. A property whose displayed values differ is mixed.
async fn snapshot(
    runtime: &RuntimeContext,
    objects: &Value,
) -> BuiltinResult<(Vec<String>, Vec<PropertyInspectorRow>)> {
    let read = call(runtime, "get", std::slice::from_ref(objects))
        .await
        .map_err(|_| invalid_object())?;
    let structs: Vec<StructValue> = match read {
        Value::Struct(fields) => vec![fields],
        Value::StructArray(array) => array.into_elements(),
        Value::Cell(cells) => cells
            .data()
            .iter()
            .map(|cell| match cell {
                Value::Struct(fields) => Ok(fields.clone()),
                _ => Err(invalid_object()),
            })
            .collect::<BuiltinResult<_>>()?,
        _ => return Err(invalid_object()),
    };
    let mut handles = Vec::with_capacity(structs.len());
    for fields in &structs {
        let mut described = HandleText::new();
        for name in HANDLE_VALUED {
            if let Some(value) = fields.fields.get(name) {
                if let Some(text) = describe_objects(runtime, name, value).await {
                    described.insert((*name).to_owned(), text);
                }
            }
        }
        handles.push(described);
    }
    Ok(rows(&structs, &handles))
}

/// Describe a handle-valued property the way MATLAB's Property Inspector
/// does: size and class of the objects it holds. A figure's Parent is the
/// graphics root. `None` leaves values that are not graphics objects (for
/// example a Title given as text) to the plain display.
async fn describe_objects(runtime: &RuntimeContext, name: &str, value: &Value) -> Option<String> {
    let (shape, elements): (Vec<usize>, Vec<Value>) = match value {
        Value::Num(number) if number.is_nan() && name == "Parent" => {
            return Some(object_text(&[1, 1], "Root"));
        }
        Value::Num(number) => (vec![1, 1], vec![Value::Num(*number)]),
        Value::Tensor(tensor) => {
            let data = tensor.as_f64_slice()?;
            if data.is_empty() {
                return Some(object_text(&[0, 0], "GraphicsPlaceholder"));
            }
            (
                tensor.shape().to_vec(),
                data.iter().map(|number| Value::Num(*number)).collect(),
            )
        }
        Value::HandleObject(_) | Value::Object(_) => (vec![1, 1], vec![value.clone()]),
        _ => return None,
    };
    let mut classes = Vec::with_capacity(elements.len());
    for element in elements {
        let kind = call(runtime, "get", &[element, Value::string("Type")])
            .await
            .ok()?;
        classes.push(graphics_class(&display(&kind)));
    }
    let first = classes.first()?.clone();
    let class = if classes.iter().all(|class| *class == first) {
        first
    } else {
        "Graphics".to_owned()
    };
    Some(object_text(&shape, &class))
}

fn object_text(shape: &[usize], class: &str) -> String {
    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
    format!("{} {class}", dims.join("×"))
}

/// The class name MATLAB shows for a graphics object of this Type.
pub(super) fn graphics_class(kind: &str) -> String {
    let known = match kind {
        "root" => "Root",
        "figure" => "Figure",
        "axes" => "Axes",
        "uiaxes" => "UIAxes",
        "polaraxes" => "PolarAxes",
        "line" => "Line",
        "surface" => "Surface",
        "patch" => "Patch",
        "image" => "Image",
        "text" => "Text",
        "scatter" => "Scatter",
        "bar" => "Bar",
        "area" => "Area",
        "stair" => "Stair",
        "stem" => "Stem",
        "errorbar" => "ErrorBar",
        "contour" => "Contour",
        "quiver" => "Quiver",
        "histogram" => "Histogram",
        "legend" => "Legend",
        "colorbar" => "ColorBar",
        "light" => "Light",
        "rectangle" => "Rectangle",
        "hggroup" => "Group",
        "hgtransform" => "Transform",
        "constantline" => "ConstantLine",
        "constantregion" => "ConstantRegion",
        "polarcompassplot" => "PolarCompassPlot",
        "numericruler" => "NumericRuler",
        "uicontrol" => "UIControl",
        "uipanel" => "Panel",
        "uitable" => "Table",
        "uimenu" => "Menu",
        "uicontextmenu" => "ContextMenu",
        "uitoolbar" => "Toolbar",
        _ => "",
    };
    if !known.is_empty() {
        return known.to_owned();
    }
    let mut chars = kind.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => "Graphics".to_owned(),
    }
}

pub(super) fn rows(
    structs: &[StructValue],
    handles: &[HandleText],
) -> (Vec<String>, Vec<PropertyInspectorRow>) {
    let types = structs
        .iter()
        .map(|fields| fields.fields.get("Type").map(display).unwrap_or_default())
        .collect();
    let Some(first) = structs.first() else {
        return (types, Vec::new());
    };
    let mut names: Vec<&str> = first
        .fields
        .iter()
        .map(|(name, _)| name)
        .filter(|name| structs.iter().all(|other| other.fields.get(name).is_some()))
        .collect();
    names.sort_by_key(|name| name.to_ascii_lowercase());
    let properties = names
        .into_iter()
        .map(|name| {
            let mut values = structs.iter().enumerate().map(|(index, fields)| {
                handles
                    .get(index)
                    .and_then(|described| described.get(name).cloned())
                    .unwrap_or_else(|| display(fields.fields.get(name).expect("common field")))
            });
            let first = values.next().unwrap_or_default();
            let uniform = values.all(|value| value == first);
            PropertyInspectorRow {
                name: name.to_owned(),
                value: uniform.then_some(first),
                editable: !read_only(name),
            }
        })
        .collect();
    (types, properties)
}

/// Short display text for one property value.
pub(super) fn display(value: &Value) -> String {
    fn number(value: f64) -> String {
        if value.fract() == 0.0 && value.abs() < 1e15 {
            format!("{}", value as i64)
        } else {
            format!("{}", (value * 1e4).round() / 1e4)
        }
    }
    match value {
        Value::Num(value) => number(*value),
        Value::Bool(true) => "on".into(),
        Value::Bool(false) => "off".into(),
        Value::CharArray(chars) if chars.rows <= 1 => {
            runmat_value::decode_utf16_code_units(chars.data()).unwrap_or_default()
        }
        Value::String(runmat_value::StringElement::Text(text)) => text.to_string(),
        Value::Tensor(tensor) => match tensor.as_f64_slice() {
            Some([]) => "[]".into(),
            Some(data)
                if data.len() <= 4 && tensor.shape().len() <= 2 && tensor.shape()[0] == 1 =>
            {
                let items: Vec<String> = data.iter().map(|v| number(*v)).collect();
                format!("[{}]", items.join(" "))
            }
            _ => shape_text(tensor.shape(), "double"),
        },
        Value::LogicalArray(array) => shape_text(&array.shape, "logical"),
        Value::Cell(cells) => shape_text(cells.shape(), "cell"),
        Value::Struct(_) | Value::StructArray(_) => "[struct]".into(),
        Value::FunctionHandle(handle) => format!("@{}", handle.name()),
        _ => "[object]".into(),
    }
}

fn shape_text(shape: &[usize], class: &str) -> String {
    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
    format!("[{} {class}]", dims.join("x"))
}

impl RuntimeContext {
    /// Apply one Property Inspector edit to every inspected object with
    /// `set`, then return the refreshed rows. Fails when no inspector is
    /// open for this session or an inspected object was deleted.
    pub async fn apply_property_inspector_edit(
        &self,
        property: &str,
        value: Value,
    ) -> BuiltinResult<Vec<PropertyInspectorRow>> {
        let session = self.session_lease();
        let objects = INSPECTED.with(|slot| {
            slot.borrow()
                .as_ref()
                .filter(|inspected| inspected.session.ptr_eq(&session))
                .map(|inspected| inspected.objects.value().clone())
        });
        let objects = objects.ok_or_else(|| {
            error(
                "RunMat:inspect:NotOpen",
                "no Property Inspector is open in this session",
            )
        })?;
        if read_only(property) {
            return Err(error(
                "RunMat:inspect:ReadOnly",
                format!("{property} is read-only"),
            ));
        }
        self.scope(async {
            require_live(self, &objects).await?;
            call(
                self,
                "set",
                &[objects.clone(), Value::string(property), value],
            )
            .await?;
            Ok(snapshot(self, &objects).await?.1)
        })
        .await
    }
}
