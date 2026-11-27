//! uibutton Icon and IconAlignment (R2026a Button properties page). Icon
//! values go through the shared `uistyle` icon ingress; the frame holds the
//! prepared icon and the control keeps the authored value for reads.

use super::{failure, language, AppControlKind, BuiltinResult, Value};
use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::builtins::plotting::properties::ui_style;
use crate::call::FunctionArgumentView;
use crate::context::RuntimeContext;
use runmat_plot::plots::app_control::AppIconAlignment;
use runmat_plot::plots::figure::UiTableIcon;

/// Push and state buttons made by `uibutton` have Icon and IconAlignment.
pub(super) fn has_icon(class: runmat_types::StaticClassIdentity, kind: AppControlKind) -> bool {
    class != runmat_types::standard::UI_CONTROL && has_icon_kind(kind)
}

pub(super) fn has_icon_kind(kind: AppControlKind) -> bool {
    matches!(
        kind,
        AppControlKind::PushButton | AppControlKind::StateButton { .. }
    )
}

/// Prepare the last Icon (uibutton) or CData (uicontrol) in `args` before
/// the frame is edited. `None`: none was given; `Some(None)`: it is '' or [].
/// CData is a truecolor image array (R2026a UIControl CData); it goes
/// through the same uistyle icon ingress and texture path as Icon pixels.
pub(super) async fn prepare_icon(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    args: FunctionArgumentView<'_>,
    classic: bool,
    name: &'static str,
) -> BuiltinResult<Option<Option<UiTableIcon>>> {
    let property = if classic { "CData" } else { "Icon" };
    let Some(value) = args
        .chunks_exact(2)
        .rfind(|pair| {
            pair.get(0)
                .and_then(|key| language::text(key, 32, name).ok())
                .is_some_and(|key| key.eq_ignore_ascii_case(property))
        })
        .and_then(|pair| pair.get(1))
    else {
        return Ok(None);
    };
    if classic {
        let shape = match value {
            Value::Tensor(tensor) => tensor.shape().to_vec(),
            _ => Vec::new(),
        };
        if matches!(value, Value::Tensor(tensor) if tensor.is_empty()) {
            return Ok(Some(None));
        }
        if shape.len() != 3 || shape[2] != 3 {
            return Err(failure(
                name,
                "CData must be an m-by-n-by-3 truecolor image array or []",
            ));
        }
    }
    match ui_style::prepare_icon(runtime, work, value).await? {
        Some(UiTableIcon::Hidden) => Err(failure(
            name,
            "Icon must be '', a predefined icon, an image file name or an image array",
        )),
        icon => Ok(Some(icon)),
    }
}

pub(super) fn parse_alignment(
    value: &Value,
    name: &'static str,
) -> BuiltinResult<AppIconAlignment> {
    let text = language::text(value, 16, name)?;
    AppIconAlignment::ALL
        .into_iter()
        .find(|alignment| text.eq_ignore_ascii_case(alignment.as_str()))
        .ok_or_else(|| {
            failure(
                name,
                "IconAlignment must be 'left', 'right', 'center', 'leftmargin', 'rightmargin', 'top' or 'bottom'",
            )
        })
}
