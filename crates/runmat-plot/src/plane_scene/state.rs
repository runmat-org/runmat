//! What the host shows about a drawing, apart from its items: layers, picks and the running command.

use runmat_types::plane::Item;
use serde::Deserialize;
use std::collections::HashMap;

/// What the host shows about the drawing, apart from its items.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct State {
    pub active_layer: Option<String>,
    pub layer_display: LayerDisplay,
    pub layer_view: LayerView,
    pub focus: Vec<String>,
    pub nets: Vec<String>,
    pub staged: Vec<String>,
    pub ghost: Vec<Item>,
    pub hovered: Option<String>,
    pub selected: Vec<String>,
    pub all_findings: bool,
    /// The grid's spacing in millimeters while it shows.
    pub grid: Option<f64>,
    /// The running command's path so far, and whether its points are marked.
    pub drawing: Vec<[f64; 2]>,
    pub rubber: Vec<[f64; 2]>,
}

/// How the layers under the active one draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LayerDisplay {
    All,
    Active,
    #[default]
    Dim,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct LayerView {
    pub hidden: Vec<String>,
    /// Every layer but the active one draws faint.
    pub single: bool,
    pub colors: HashMap<String, String>,
    pub opacity: HashMap<String, f32>,
}

/// Drawn whatever the active layer.
pub(super) fn always_shown(layer: &str) -> bool {
    matches!(
        layer,
        "DRC"
            | "Rooms"
            | "Edge.Cuts"
            | "Ratsnest"
            | "Drills"
            | "Dimensions"
            | "Preview"
            | "F.SilkS"
            | "Flex"
    )
}
