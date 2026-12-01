//! Property Inspector requests from `inspect` go to the selected application
//! host. The host draws the panel; edits come back through
//! `RuntimeContext::apply_property_inspector_edit`.
use super::RuntimeContext;
use crate::RuntimeError;
use std::rc::Rc;

/// One property row of the inspected objects. `value` is `None` when the
/// selected objects hold different values (a mixed row).
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PropertyInspectorRow {
    pub name: String,
    pub value: Option<String>,
    /// True when the property accepts edits through the inspector.
    pub editable: bool,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PropertyInspectorRequest {
    /// Show these objects. `types` lists each object's Type in order; an
    /// empty list is the empty inspector `inspect` opens with no Figure.
    /// `properties` holds only the properties every object has.
    Open {
        types: Vec<String>,
        properties: Vec<PropertyInspectorRow>,
    },
    Close,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "snake_case",
    from = "PropertyInspectorWireResponse"
)]
pub enum PropertyInspectorResponse {
    Shown,
    Closed,
}

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum PropertyInspectorWireResponse {
    Shown {},
    Closed {},
}

impl From<PropertyInspectorWireResponse> for PropertyInspectorResponse {
    fn from(value: PropertyInspectorWireResponse) -> Self {
        match value {
            PropertyInspectorWireResponse::Shown {} => Self::Shown,
            PropertyInspectorWireResponse::Closed {} => Self::Closed,
        }
    }
}

pub(crate) async fn request(
    runtime: &RuntimeContext,
    request: Rc<PropertyInspectorRequest>,
) -> Result<PropertyInspectorResponse, RuntimeError> {
    let host = runtime.service_ports().host().ok_or_else(unavailable)?;
    runtime
        .cpu_cooperation()
        .await_cancellable(async { host.request_property_inspector(request).await })
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?
}

pub(crate) fn unavailable() -> RuntimeError {
    crate::build_runtime_error("The selected host does not provide a Property Inspector")
        .with_identifier("RunMat:host:PropertyInspectorUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inspector_wire_shapes_are_exact() {
        let open = PropertyInspectorRequest::Open {
            types: vec!["figure".into()],
            properties: vec![PropertyInspectorRow {
                name: "Name".into(),
                value: None,
                editable: true,
            }],
        };
        assert_eq!(
            serde_json::to_value(&open).unwrap(),
            serde_json::json!({"kind":"open","types":["figure"],"properties":[{"name":"Name","value":null,"editable":true}]})
        );
        assert_eq!(
            serde_json::to_value(PropertyInspectorRequest::Close).unwrap(),
            serde_json::json!({"kind":"close"})
        );
        assert!(serde_json::from_value::<PropertyInspectorResponse>(
            serde_json::json!({"kind":"shown","extra":1})
        )
        .is_err());
        assert_eq!(
            serde_json::from_value::<PropertyInspectorResponse>(
                serde_json::json!({"kind":"closed"})
            )
            .unwrap(),
            PropertyInspectorResponse::Closed
        );
    }
}
