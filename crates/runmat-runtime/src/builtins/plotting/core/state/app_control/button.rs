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

/// Prepare the last Icon in `args` before the frame is edited. `None`: no
/// Icon was given; `Some(None)`: Icon is ''.
pub(super) async fn prepare_icon(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    args: FunctionArgumentView<'_>,
    name: &'static str,
) -> BuiltinResult<Option<Option<UiTableIcon>>> {
    let Some(value) = args
        .chunks_exact(2)
        .filter(|pair| {
            pair.get(0)
                .and_then(|key| language::text(key, 32, name).ok())
                .is_some_and(|key| key.eq_ignore_ascii_case("Icon"))
        })
        .last()
        .and_then(|pair| pair.get(1))
    else {
        return Ok(None);
    };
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
