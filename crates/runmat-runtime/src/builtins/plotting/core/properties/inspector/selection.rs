//! Common display properties of exact receivers admitted to the same pane.

use super::{
    capture_scene, figure_read, inspector_error, map_figure_error, receiver, BuiltinResult,
    CancellationToken, GraphicsPropertySelection, GraphicsReceiverKind, GraphicsReceiverRef,
    InspectorOwner, LocalWeak, RuntimeContext, RuntimeGraphicsPresentationService, Value, INSPECT,
};
use std::future::Future;

const MAX_SELECTED_OBJECTS: usize = 64;

/// A displayed field shared by every selected object.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphicsInspectorValue<T> {
    Uniform(T),
    Mixed,
}

/// An owned snapshot of the fields shared by all selected objects.
/// Selections in one Figure can edit the shared visibility of this exact scene.
#[derive(Debug)]
pub struct SelectedGraphicsInspection {
    object_count: usize,
    name: Option<GraphicsInspectorValue<String>>,
    number_title: Option<GraphicsInspectorValue<bool>>,
    visible: GraphicsInspectorValue<bool>,
    edit: Option<VisibilityReceipt>,
}

#[derive(Debug)]
struct VisibilityReceipt {
    owner: InspectorOwner,
    selected: LocalWeak<()>,
    scenes: Vec<GraphicsPropertySelection>,
}

impl SelectedGraphicsInspection {
    pub fn object_count(&self) -> usize {
        self.object_count
    }

    pub fn name(&self) -> Option<GraphicsInspectorValue<&str>> {
        self.name.as_ref().map(|value| match value {
            GraphicsInspectorValue::Uniform(value) => {
                GraphicsInspectorValue::Uniform(value.as_str())
            }
            GraphicsInspectorValue::Mixed => GraphicsInspectorValue::Mixed,
        })
    }

    pub fn number_title(&self) -> Option<GraphicsInspectorValue<bool>> {
        self.number_title
    }

    pub fn visible(&self) -> GraphicsInspectorValue<bool> {
        self.visible
    }

    /// Whether the displayed selection belongs to one Figure scene.
    /// Runtime still checks the original receipt at edit time.
    pub fn can_edit_visible(&self) -> bool {
        self.edit.is_some()
    }

    /// Edit all selected receivers in one scene commit. An error before the
    /// commit changes no receiver. After the commit, a presentation error
    /// can leave the new values in the model; refresh before retrying.
    pub fn apply_visible(
        self,
        runtime: &RuntimeContext,
        visible: bool,
    ) -> impl Future<Output = BuiltinResult<()>> + '_ {
        let cancellation = runtime.cancellation();
        runtime.scope(async move {
            let VisibilityReceipt {
                owner,
                selected,
                scenes,
            } = self
                .edit
                .ok_or_else(|| inspector_error("group visibility requires one Figure scene"))?;
            let check = || owner.check_selection(runtime, &cancellation, &selected);
            let host = check()?;
            receiver::set_selected_visibility_group(
                runtime,
                host.as_ref(),
                &scenes,
                visible,
                INSPECT,
                |proposal| {
                    check()?;
                    host.admit_property_inspection(proposal)?;
                    check().map(|_| ())
                },
            )
            .await
        })
    }

    fn intersect(&mut self, data: Reading) {
        self.object_count += 1;
        intersect(&mut self.name, data.name);
        intersect(&mut self.number_title, data.number_title);
        compare(&mut self.visible, data.visible);
    }
}

struct Reading {
    name: Option<String>,
    number_title: Option<bool>,
    visible: bool,
}

impl From<Reading> for SelectedGraphicsInspection {
    fn from(data: Reading) -> Self {
        Self {
            object_count: 1,
            name: data.name.map(GraphicsInspectorValue::Uniform),
            number_title: data.number_title.map(GraphicsInspectorValue::Uniform),
            visible: GraphicsInspectorValue::Uniform(data.visible),
            edit: None,
        }
    }
}

fn intersect<T: Eq>(field: &mut Option<GraphicsInspectorValue<T>>, value: Option<T>) {
    match (field.as_mut(), value) {
        (Some(current), Some(value)) => compare(current, value),
        _ => *field = None,
    }
}

fn compare<T: Eq>(field: &mut GraphicsInspectorValue<T>, value: T) {
    if matches!(field, GraphicsInspectorValue::Uniform(current) if *current != value) {
        *field = GraphicsInspectorValue::Mixed;
    }
}

pub(super) struct CapturedSelection {
    selections: Vec<GraphicsPropertySelection>,
    summary: SelectedGraphicsInspection,
}

impl CapturedSelection {
    pub(super) fn ensure_current(&self) -> BuiltinResult<()> {
        GraphicsPropertySelection::ensure_all_current(&self.selections)
            .map_err(|error| map_figure_error(INSPECT, error))
    }

    pub(super) fn receivers(&self) -> Box<[GraphicsReceiverRef]> {
        self.selections
            .iter()
            .map(|item| item.receiver().clone())
            .collect()
    }

    pub(super) fn into_receipt(
        mut self,
        owner: InspectorOwner,
        selected: LocalWeak<()>,
    ) -> SelectedGraphicsInspection {
        if self
            .selections
            .split_first()
            .is_some_and(|(first, others)| {
                others.iter().all(|target| {
                    target
                        .figure_receiver()
                        .shares_lease(first.figure_receiver())
                        && target.scene_lease().shares_lease(first.scene_lease())
                })
            })
        {
            self.summary.edit = Some(VisibilityReceipt {
                owner,
                selected,
                scenes: self.selections,
            });
        }
        self.summary
    }
}

pub(super) fn capture(
    runtime: &RuntimeContext,
    host: &dyn RuntimeGraphicsPresentationService,
    receivers: &[GraphicsReceiverRef],
    cancellation: &CancellationToken,
) -> BuiltinResult<CapturedSelection> {
    if receivers.is_empty() || receivers.len() > MAX_SELECTED_OBJECTS {
        return Err(inspector_error("select between 1 and 64 graphics objects"));
    }
    let mut selections: Vec<GraphicsPropertySelection> = Vec::with_capacity(receivers.len());
    let mut summary: Option<SelectedGraphicsInspection> = None;
    for receiver in receivers {
        if !matches!(
            receiver.kind(),
            GraphicsReceiverKind::Figure { .. } | GraphicsReceiverKind::Axes { .. }
        ) {
            return Err(inspector_error(
                "selected objects must be live Figures or Axes",
            ));
        }
        if selections
            .iter()
            .any(|item| item.receiver().shares_lease(receiver))
        {
            continue;
        }
        let (selection, scene) = capture_scene(runtime, host, receiver, cancellation)?;
        let data = if matches!(receiver.kind(), GraphicsReceiverKind::Figure { .. }) {
            let figure = scene.figure();
            Reading {
                name: Some(figure_read::name(figure).to_owned()),
                number_title: Some(figure.number_title),
                visible: figure.visible,
            }
        } else {
            let Value::Bool(visible) =
                super::super::axes_read::get_selected(&selection, Some("Visible"), INSPECT)?
            else {
                return Err(inspector_error(
                    "selected axes returned an invalid visibility",
                ));
            };
            Reading {
                name: None,
                number_title: None,
                visible,
            }
        };
        if let Some(summary) = summary.as_mut() {
            summary.intersect(data);
        } else {
            summary = Some(data.into());
        }
        selections.push(selection);
    }
    let summary = summary.ok_or_else(|| inspector_error("no live objects were selected"))?;
    Ok(CapturedSelection {
        selections,
        summary,
    })
}
