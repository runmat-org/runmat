//! Authored wall-layer controls and their resolution into graded wall layers of the metric field.
//!
//! A control names one face region (the same named regions constraints and loads select) and
//! asks for `layers` cells against it: the first `first_height_m` tall, each following one
//! `growth` times taller. Controls are part of the request identity; a request without them
//! encodes exactly as before. Once the geometry is materialized the region resolves to its
//! faces, and every face becomes one `MetricWallLayer` of the shared metric field, so the curve,
//! surface and volume stages of every analysis family read the layers from the one resolved
//! request. Where two controls reach the same face, the thinner first height wins.

use std::collections::{BTreeMap, BTreeSet};

use runmat_geometry_core::PersistentEntityKind;
use runmat_meshing_size::metric::{
    MetricWallLayer, MAXIMUM_WALL_LAYERS, MAXIMUM_WALL_LAYER_GROWTH,
};
use serde::{Deserialize, Serialize};

use super::{MeshSizeControlTarget, MeshingContractError, MeshingRequest, NamedRegionEntities};

/// One authored wall-layer control on a named face region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshBoundaryLayerControl {
    /// Authored control name, unique within the mesh.
    pub control_id: String,
    /// Named face region the layers stand on.
    pub region_id: String,
    /// Height of the cells against the wall.
    pub first_height_m: f64,
    /// Ratio between the heights of consecutive layers, from 1 to 2.
    pub growth: f64,
    /// Number of graded layers, from 1 to 64.
    pub layers: u32,
}

impl MeshBoundaryLayerControl {
    pub fn validate(&self) -> Result<(), MeshingContractError> {
        let invalid = |reason: String| MeshingContractError::invalid("mesh boundary layer", reason);
        if self.control_id.trim().is_empty() || self.region_id.trim().is_empty() {
            return Err(invalid("control and region names must not be empty".into()));
        }
        if !self.first_height_m.is_finite() || self.first_height_m <= 0.0 {
            return Err(invalid(format!(
                "control `{}` must request a finite positive first height",
                self.control_id
            )));
        }
        if !self.growth.is_finite() || !(1.0..=MAXIMUM_WALL_LAYER_GROWTH).contains(&self.growth) {
            return Err(invalid(format!(
                "control `{}` growth must be from 1 to {MAXIMUM_WALL_LAYER_GROWTH}",
                self.control_id
            )));
        }
        if !(1..=MAXIMUM_WALL_LAYERS).contains(&self.layers) {
            return Err(invalid(format!(
                "control `{}` layers must be from 1 to {MAXIMUM_WALL_LAYERS}",
                self.control_id
            )));
        }
        Ok(())
    }
}

/// Validates a control list: each control valid, at most one control per named region,
/// canonically ordered by unique control name.
pub fn validate_boundary_layers(
    controls: &[MeshBoundaryLayerControl],
) -> Result<(), MeshingContractError> {
    let mut regions = BTreeSet::new();
    for control in controls {
        control.validate()?;
        if !regions.insert(control.region_id.as_str()) {
            return Err(MeshingContractError::invalid(
                "mesh boundary layers",
                format!(
                    "region `{}` has more than one boundary layer",
                    control.region_id
                ),
            ));
        }
    }
    if controls
        .windows(2)
        .any(|pair| pair[0].control_id >= pair[1].control_id)
    {
        return Err(MeshingContractError::invalid(
            "mesh boundary layers",
            "control names must be unique and ordered",
        ));
    }
    Ok(())
}

impl MeshingRequest {
    /// Resolves the authored boundary-layer controls against the materialized geometry: each
    /// control's named region must be a face region, and each of its faces gets one wall layer.
    /// Layers already on the request stay; resolution is idempotent.
    pub(super) fn resolve_boundary_layers(
        &self,
        regions: &BTreeMap<String, NamedRegionEntities>,
    ) -> Result<Self, MeshingContractError> {
        if self.boundary_layers.is_empty() {
            return Ok(self.clone());
        }
        let mut layers = self
            .metric
            .wall_layers
            .iter()
            .map(|layer| (layer.entity_id.clone(), layer.clone()))
            .collect::<BTreeMap<_, _>>();
        for control in &self.boundary_layers {
            let region = regions.get(&control.region_id).ok_or_else(|| {
                MeshingContractError::invalid(
                    "mesh boundary layer region",
                    format!(
                        "control `{}` names unknown geometry region `{}`",
                        control.control_id, control.region_id
                    ),
                )
            })?;
            if region.target != MeshSizeControlTarget::Face {
                return Err(MeshingContractError::invalid(
                    "mesh boundary layer region",
                    format!(
                        "control `{}` needs a face region but `{}` holds {:?} entities",
                        control.control_id, control.region_id, region.target
                    ),
                ));
            }
            for entity in &region.entity_ids {
                if entity.kind != PersistentEntityKind::Face {
                    return Err(MeshingContractError::invalid(
                        "mesh boundary layer region",
                        format!(
                            "region `{}` resolved to a {:?} entity",
                            control.region_id, entity.kind
                        ),
                    ));
                }
                let layer = MetricWallLayer {
                    entity_id: entity.clone(),
                    first_height_m: control.first_height_m,
                    growth: control.growth,
                    layers: control.layers,
                };
                match layers.get(entity) {
                    Some(existing) if !thinner(&layer, existing) => {}
                    _ => {
                        layers.insert(entity.clone(), layer);
                    }
                }
            }
        }
        let mut resolved = self.clone();
        resolved.metric.wall_layers = layers.into_values().collect();
        Ok(resolved)
    }
}

/// Canonical precedence where two controls reach one face: the thinner first height, then the
/// slower growth, then more layers.
fn thinner(candidate: &MetricWallLayer, existing: &MetricWallLayer) -> bool {
    candidate
        .first_height_m
        .total_cmp(&existing.first_height_m)
        .then(candidate.growth.total_cmp(&existing.growth))
        .then(existing.layers.cmp(&candidate.layers))
        .is_lt()
}

#[cfg(test)]
mod tests;
