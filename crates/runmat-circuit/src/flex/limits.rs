//! The process limits flex checks measure against: one registry the reader, the printer, the
//! checks and the docs share.
//!
//! A limit the layout doesn't write takes RunMat's screening default, drawn from published
//! fabricator guidance, and a finding against it is a warning. Writing the limit in
//! `flex_limits` states what the fabricator agreed to, and a finding against it is an error.

use crate::elab::Severity;
use crate::geom::Coord;
use runmat_rules::SourceKey;
use std::collections::BTreeMap;

/// The limit's unit: a length in nanometres, or a multiple of the finished thickness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitUnit {
    Length,
    Ratio,
}

#[derive(Clone, Copy, Debug)]
pub struct LimitDef {
    pub key: &'static str,
    pub unit: LimitUnit,
    /// Nanometres, or the ratio.
    pub default: f64,
    pub summary: &'static str,
}

const fn length(key: &'static str, um: i64, summary: &'static str) -> LimitDef {
    LimitDef {
        key,
        unit: LimitUnit::Length,
        default: (um * 1000) as f64,
        summary,
    }
}

const fn ratio(key: &'static str, default: f64, summary: &'static str) -> LimitDef {
    LimitDef {
        key,
        unit: LimitUnit::Ratio,
        default,
        summary,
    }
}

pub const INSTALL_ONE: &str = "install_one_layer";
pub const INSTALL_TWO: &str = "install_two_layer";
pub const INSTALL_MULTI: &str = "install_multilayer";
pub const REPEATED_ONE: &str = "repeated_one_layer";
pub const REPEATED_TWO: &str = "repeated_two_layer";
pub const REPEATED_MULTI: &str = "repeated_multilayer";
pub const BEND_SETBACK: &str = "bend_setback";
pub const STIFFENER_TO_BEND: &str = "stiffener_to_bend";
pub const BEND_TO_TRANSITION: &str = "bend_to_transition";
pub const RIGID_SETBACK: &str = "rigid_setback";
pub const FLEX_SETBACK: &str = "flex_setback";
pub const INSIDE_RADIUS: &str = "inside_radius";
pub const COVERLAY_WEB: &str = "coverlay_web";
pub const COVERLAY_RADIUS: &str = "coverlay_radius";
pub const COVERLAY_REGISTRATION: &str = "coverlay_registration";
pub const COVERLAY_FLOW: &str = "coverlay_flow";
pub const COVERLAY_OVERLAP: &str = "coverlay_overlap";
pub const STIFFENER_TO_EDGE: &str = "stiffener_to_edge";
pub const STIFFENER_SETBACK: &str = "stiffener_setback";
pub const STIFFENER_HOLE: &str = "stiffener_hole";

/// Every key of `flex_limits`, in print order.
pub const FLEX_LIMITS: [LimitDef; 20] = [
    ratio(INSTALL_ONE, 10.0, "Least inside radius of a bend made once, over the thickness: one copper layer."),
    ratio(INSTALL_TWO, 10.0, "Least inside radius of a bend made once, over the thickness: two copper layers."),
    ratio(INSTALL_MULTI, 20.0, "Least inside radius of a bend made once, over the thickness: three or more copper layers."),
    ratio(REPEATED_ONE, 100.0, "Least inside radius of a bend flexed in service, over the thickness: one copper layer."),
    ratio(REPEATED_TWO, 150.0, "Least inside radius of a bend flexed in service, over the thickness: two copper layers."),
    ratio(REPEATED_MULTI, 0.0, "Least inside radius of a bend flexed in service, over the thickness: three or more copper layers. It has no default; the construction needs qualifying."),
    length(BEND_SETBACK, 500, "Holes, lands and parts to the edge of a bend."),
    length(STIFFENER_TO_BEND, 500, "Stiffener edge to the edge of a bend."),
    length(BEND_TO_TRANSITION, 500, "Edge of a bend to rigid material."),
    length(RIGID_SETBACK, 1000, "Plated holes in rigid material to the flex."),
    length(FLEX_SETBACK, 1000, "Holes, lands and parts on flex to rigid material."),
    length(INSIDE_RADIUS, 800, "Inside corner radius of the outline and cutouts in flex."),
    length(COVERLAY_WEB, 350, "Coverlay left between two windows."),
    length(COVERLAY_RADIUS, 0, "Corner radius of a coverlay window."),
    length(COVERLAY_REGISTRATION, 100, "How far the coverlay may shift from the copper."),
    length(COVERLAY_FLOW, 100, "How far coverlay adhesive flows into a window."),
    length(COVERLAY_OVERLAP, 300, "How far the coverlay reaches into rigid material."),
    length(STIFFENER_TO_EDGE, 0, "Stiffener edge to the board edge, inside the outline."),
    length(STIFFENER_SETBACK, 1270, "Plated holes in flex to the edge of a stiffener."),
    length(STIFFENER_HOLE, 200, "Stiffener hole edge to the edge of the board hole under it."),
];

pub fn definition(key: &str) -> Option<&'static LimitDef> {
    FLEX_LIMITS.iter().find(|d| d.key == key)
}

/// The limits a layout writes. Equal by value: moving the line changes no check.
#[derive(Clone, Debug, Default)]
pub struct FlexLimits {
    written: BTreeMap<&'static str, f64>,
    sources: BTreeMap<&'static str, SourceKey>,
}

impl PartialEq for FlexLimits {
    fn eq(&self, o: &Self) -> bool {
        self.written == o.written
    }
}

/// A limit as a check applies it.
#[derive(Clone, Debug)]
pub struct Limit {
    /// Nanometres, or the ratio.
    pub value: f64,
    /// `flex_limits.<key>` when written, `default.<key>` otherwise.
    pub rule: String,
    pub source: SourceKey,
    pub severity: Severity,
}

impl Limit {
    pub fn length(&self) -> Coord {
        self.value.round() as Coord
    }
}

impl FlexLimits {
    pub fn is_empty(&self) -> bool {
        self.written.is_empty()
    }
    /// Writes a limit. `key` must be in [`FLEX_LIMITS`].
    pub fn set(&mut self, key: &str, value: f64, source: SourceKey) -> bool {
        let Some(d) = definition(key) else {
            return false;
        };
        self.written.insert(d.key, value);
        self.sources.insert(d.key, source);
        true
    }
    pub fn written(&self, key: &str) -> Option<f64> {
        self.written.get(key).copied()
    }
    pub fn get(&self, key: &str) -> Limit {
        let default = definition(key).map_or(0.0, |d| d.default);
        match self.written.get(key) {
            Some(v) => Limit {
                value: *v,
                rule: format!("flex_limits.{key}"),
                source: self.sources.get(key).cloned().unwrap_or_default(),
                severity: Severity::Error,
            },
            None => Limit {
                value: default,
                rule: format!("default.{key}"),
                source: SourceKey::default(),
                severity: Severity::Warning,
            },
        }
    }
    pub fn length(&self, key: &str) -> Coord {
        self.get(key).length()
    }
}
