mod accuracy;
mod assessment;
pub(super) mod display;
mod header;
mod impact;
mod initial_conditions;
mod load_cases;
mod lower;
mod member_orientation;
mod member_properties;
mod modal_reduction;
mod output;
mod prestressed_harmonic;
mod requirements;
mod step_members;
mod study;
mod thermal_preload;
mod turbulence;
mod values;

use super::{CheckedFeaDeclaration, CheckedGeometryInspection};
use crate::{BoundFeaProgram, FeaDiagnostic, FeaSymbolKey, FeaSymbolKind, LogicalSourcePath};
use runmat_analysis_core::{AuthoredModel, AuthoredStudy};
use runmat_geometry_core::GeometryDefinition;
use runmat_meshing_core::MeshDefinition;
use std::collections::BTreeMap;

pub(crate) use output::{field_location, field_reference_type};
pub use output::{
    step_field_admission, step_published_fields, StepFieldRefusal, FIELD_LOCATION_CODE,
};
pub(crate) use study::symbol_key as resolve_symbol_key;
pub(crate) use values::canonical_scalar;

pub fn lower_studies(
    bound: &BoundFeaProgram,
    declarations: &BTreeMap<(LogicalSourcePath, FeaSymbolKey), CheckedFeaDeclaration>,
    models: &BTreeMap<(LogicalSourcePath, FeaSymbolKey), AuthoredModel>,
    geometries: &BTreeMap<(LogicalSourcePath, FeaSymbolKey), GeometryDefinition>,
    meshes: &BTreeMap<(LogicalSourcePath, FeaSymbolKey), MeshDefinition>,
    inspections: &BTreeMap<(LogicalSourcePath, String), CheckedGeometryInspection>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> BTreeMap<(LogicalSourcePath, FeaSymbolKey), AuthoredStudy> {
    let context = study::StudyLowering {
        bound,
        declarations,
        models,
        geometries,
        meshes,
        inspections,
    };
    declarations
        .iter()
        .filter(|((_, key), _)| key.kind == FeaSymbolKind::Study)
        .filter_map(|(identity, declaration)| {
            study::lower(&context, declaration, diagnostics).map(|study| (identity.clone(), study))
        })
        .collect()
}
