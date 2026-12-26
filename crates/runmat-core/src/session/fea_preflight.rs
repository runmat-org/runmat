//! Fast advisory planning from checked source and existing preview measurements.
//! No geometry materialization, solver mesh, assembly, or numerical solve occurs here.
//!
//! The check estimates the solver mesh from the imported preview's measure and the mesh
//! settings, then the memory of the solid plan the study runs (static or modal) from those
//! counts, so a study too large for its target is refused with numbers before Run instead of
//! after meshing. Browser admission here and in serial preparation is one function,
//! [`browser_solve`].
use super::fea_browser_budget::{BrowserResourceLimit, BrowserResourceTerm};
use super::CheckedFeaSessionSource;
use runmat_analysis_fea::planning::operations::{
    estimate_static_solid_operations_from_counts, FeaOperationEstimate,
};
use runmat_analysis_fea::planning::resource::{
    estimate_modal_solid_from_counts, estimate_static_solid_from_counts,
};
use runmat_geometry_core::GeometryDefinitionSource;
use runmat_meshing_core::{
    estimate_solid_mesh_size, MeshDimension, MeshSizeDriver, MeshSizeEstimate,
    MeshingRequestSettings, SolidMeshCounts,
};
use runmat_runtime::analysis::{AnalysisResourceLimit, FeaRootSelector, ResolvedFeaRoot};

/// The code of a native refusal at check time.
pub const RESOURCE_LIMIT_CODE: &str = "RM.FEA.RUN_STUDY.RESOURCE_LIMIT";
const NATIVE_NEXT_ACTION: &str =
    "Coarsen the mesh (a larger target_size or maximum_deviation) or run on a machine with more memory.";

pub struct FeaExecutionPreflight {
    /// The check-time mesh and memory estimate; absent without a measured imported preview.
    pub estimate: Option<FeaCheckEstimate>,
    pub browser_supported: bool,
    pub desktop_reason: Option<&'static str>,
}

/// The solver mesh a study's settings are estimated to make, and the memory its static solve
/// is estimated to need. An estimate, not an allocation certificate: execution plans the exact
/// mesh and admits it again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeaCheckEstimate {
    pub element_count: u64,
    pub node_count: u64,
    /// The mesh setting or geometry that sets the size of most of the elements.
    pub size_driver: MeshSizeDriver,
    /// Resident bytes of the browser's plan with the prepared mesh (the static multigrid plan
    /// or the modal LOBPCG plan); absent for studies the browser does not run.
    pub memory_bytes: Option<u64>,
    /// Scratch bytes of the same plan.
    pub scratch_bytes: Option<u64>,
    /// The study's authored resident ceiling; `u64::MAX` without one.
    pub authored_resident_bytes: u64,
    /// The estimated mesh and the share of its boundary on curved surfaces, in parts per
    /// million, which size the operations estimate; absent for studies other than one linear
    /// static solid step.
    pub static_solid_operations: Option<(SolidMeshCounts, u32)>,
}

impl FeaCheckEstimate {
    /// The admitted budget of a target offering `platform_bytes`: min(authored, platform).
    pub fn admitted_bytes(&self, platform_bytes: u64) -> u64 {
        self.authored_resident_bytes.min(platform_bytes)
    }

    /// The operations the run is estimated to charge on a target offering `platform_bytes`,
    /// which chooses its solve path; `None` without a static solid estimate.
    pub fn operations(&self, platform_bytes: u64) -> Option<FeaOperationEstimate> {
        let (counts, curved_parts_per_million) = self.static_solid_operations?;
        estimate_static_solid_operations_from_counts(
            counts,
            f64::from(curved_parts_per_million) / 1.0e6,
            self.admitted_bytes(platform_bytes),
        )
        .ok()
    }

    /// The browser refusal when the estimate exceeds one numerical worker's budget.
    pub fn browser_limit(&self, instance_budget_bytes: u64) -> Option<BrowserResourceLimit> {
        let maximum = self.admitted_bytes(instance_budget_bytes);
        let check = |term, required: Option<u64>| {
            required.and_then(|required| BrowserResourceLimit::check(term, required, maximum).err())
        };
        check(BrowserResourceTerm::EstimatedMemory, self.memory_bytes)
            .or_else(|| check(BrowserResourceTerm::EstimatedScratch, self.scratch_bytes))
    }

    /// The native refusal when the estimate exceeds the memory this machine admits a run.
    pub fn native_limit(&self, machine_bytes: u64) -> Option<AnalysisResourceLimit> {
        let maximum = self.admitted_bytes(machine_bytes);
        [
            (BrowserResourceTerm::EstimatedMemory, self.memory_bytes),
            (BrowserResourceTerm::EstimatedScratch, self.scratch_bytes),
        ]
        .into_iter()
        .find_map(|(term, required)| {
            let required = required.filter(|required| *required > maximum)?;
            Some(AnalysisResourceLimit {
                code: RESOURCE_LIMIT_CODE.to_owned(),
                term: term.name().to_owned(),
                required_bytes: Some(required),
                maximum_bytes: maximum,
                next_action: NATIVE_NEXT_ACTION.to_owned(),
            })
        })
    }
}

/// What the check says when a study's solid mesh is estimated above the most elements its run
/// accepts, or `None`. The estimate can be off, so this is a note and never refuses a study.
fn element_limit_note(mesh: MeshSizeEstimate, maximum_elements: u64) -> Option<String> {
    let estimated = mesh.counts.tetrahedra;
    if estimated <= maximum_elements {
        return None;
    }
    let mut note = format!(
        "this mesh is estimated at about {} tetrahedra, and a run accepts at most {}. The \
         estimate was made without meshing.",
        rounded_count(estimated),
        rounded_count(maximum_elements)
    );
    if mesh.driver == MeshSizeDriver::WallThickness {
        note.push_str(
            " For thin walls, a `triangles` mesh with a shell section needs far fewer elements.",
        );
    }
    Some(note)
}

/// Whole millions from 20 million, tenths of a million from 1 million, and the count below.
fn rounded_count(count: u64) -> String {
    let millions = count as f64 / 1.0e6;
    if millions >= 20.0 {
        format!("{millions:.0} million")
    } else if millions >= 1.0 {
        format!("{} million", (millions * 10.0).round() / 10.0)
    } else {
        count.to_string()
    }
}

/// Why a simulation group runs in the desktop app.
pub(super) const GROUP_DESKTOP_REASON: &str = "Run simulation groups in the desktop app.";
/// Why a study with assessment functions runs in the desktop app.
pub(super) const ASSESSMENT_FUNCTION_DESKTOP_REASON: &str =
    "Run simulations with assessment functions in the desktop app.";
/// Why a study of another simulation type runs in the desktop app.
pub(super) const SIMULATION_TYPE_DESKTOP_REASON: &str =
    "Run this simulation type in the desktop app.";

/// The solve the browser's serial host runs for a study.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BrowserSolve {
    /// One linear static structural step.
    LinearStatic,
    /// One structural modal extraction step.
    Modal,
}

/// Browser admission of a study's assessments, shared by the check and by Run.
pub(super) fn assessment_desktop_reason(
    assessments: &[runmat_analysis_core::AuthoredAssessment],
) -> Option<&'static str> {
    assessments
        .iter()
        .any(|assessment| {
            matches!(
                assessment.rule,
                runmat_analysis_core::AssessmentRule::Function { .. }
            )
        })
        .then_some(ASSESSMENT_FUNCTION_DESKTOP_REASON)
}

/// Browser admission of a realized study, shared by the check and by Run: the solve the serial
/// host runs, or why the study runs in the desktop app. The browser runs one structural step,
/// linear static or modal extraction, on imported or constructed geometry.
pub(super) fn browser_solve(
    steps: &[runmat_analysis_core::ProcedureStep],
    geometry: &GeometryDefinitionSource,
) -> Result<BrowserSolve, &'static str> {
    use runmat_analysis_core::{AnalysisProcedure, PhysicsFamily};
    if !matches!(
        geometry,
        GeometryDefinitionSource::Imported(_) | GeometryDefinitionSource::Constructed(_)
    ) {
        return Err(SIMULATION_TYPE_DESKTOP_REASON);
    }
    match steps {
        [step] if step.family == PhysicsFamily::Structural => match step.procedure {
            AnalysisProcedure::Static => Ok(BrowserSolve::LinearStatic),
            AnalysisProcedure::ModalExtraction => Ok(BrowserSolve::Modal),
            _ => Err(SIMULATION_TYPE_DESKTOP_REASON),
        },
        _ => Err(SIMULATION_TYPE_DESKTOP_REASON),
    }
}

/// The planning policy the browser plans a study's workloads with.
pub(super) fn browser_planning_policy() -> runmat_analysis_fea::study::StructuralStudyPlanningPolicy
{
    runmat_analysis_fea::study::StructuralStudyPlanningPolicy {
        backend: runmat_analysis_fea::ComputeBackend::Cpu,
        numerics: runmat_analysis_fea::study::StructuralNumericalPlanningPolicy::production(),
    }
}

impl CheckedFeaSessionSource {
    /// The note of the study `selector` names, or of the only study of the document, when its
    /// solid mesh is estimated above the most elements a run accepts.
    pub fn element_limit_note(&self, selector: Option<&FeaRootSelector>) -> Option<String> {
        let Ok(ResolvedFeaRoot::Study(resolved)) = self.resolve_root(selector) else {
            return None;
        };
        let GeometryDefinitionSource::Imported(imported) = &resolved.geometry.source else {
            return None;
        };
        let settings = &resolved.mesh.settings;
        let mesh = solid_mesh_size(imported.preview_measure.as_ref()?, settings)?;
        element_limit_note(mesh, settings.limits.maximum_elements)
    }

    pub fn fea_execution_preflight(&self) -> Result<FeaExecutionPreflight, String> {
        self.fea_execution_preflight_coarsened(1.0)
    }

    /// The preflight of this study with its mesh coarsened by `scale`: the target size times
    /// `scale` and the chordal deviation times `scale^2`, which keeps the curvature-limited size
    /// (`sqrt(8 R d)`) in the same proportion. A memory refusal searches these for a mesh that fits.
    pub(super) fn fea_execution_preflight_coarsened(
        &self,
        scale: f64,
    ) -> Result<FeaExecutionPreflight, String> {
        let root = self.resolve_root(None).map_err(|e| e.to_string())?;
        let ResolvedFeaRoot::Study(resolved) = root else {
            return Ok(FeaExecutionPreflight {
                estimate: None,
                browser_supported: false,
                desktop_reason: Some(GROUP_DESKTOP_REASON),
            });
        };
        let measure = match &resolved.geometry.source {
            GeometryDefinitionSource::Imported(imported) => imported.preview_measure.as_ref(),
            _ => None,
        };
        let mesh = measure.and_then(|measure| {
            solid_mesh_size(measure, &coarsened(&resolved.mesh.settings, scale))
        });
        let counts = mesh.map(|mesh| mesh.counts);
        let curved_share = measure.map_or(0, curved_parts_per_million);
        let element_estimate = |memory: Option<(u64, u64)>, authored: u64, operations: bool| {
            mesh.map(|MeshSizeEstimate { counts, driver }| FeaCheckEstimate {
                element_count: counts.tetrahedra,
                node_count: counts.nodes(),
                size_driver: driver,
                memory_bytes: memory.map(|(memory, _)| memory),
                scratch_bytes: memory.map(|(_, scratch)| scratch),
                authored_resident_bytes: authored,
                static_solid_operations: operations.then_some((counts, curved_share)),
            })
        };
        if let Some(reason) = assessment_desktop_reason(&resolved.study.assessments) {
            return Ok(FeaExecutionPreflight {
                estimate: element_estimate(None, u64::MAX, false),
                browser_supported: false,
                desktop_reason: Some(reason),
            });
        }
        let realized = resolved
            .study
            .realize_with_models(&resolved.models, &resolved.geometry, &[])
            .map_err(|e| e.to_string())?;
        let steps = &realized.sequence.steps;
        let solve = browser_solve(steps, &resolved.geometry.source);
        let authored = steps
            .iter()
            .map(|step| step.accuracy.resources.resident_byte_budget())
            .min()
            .unwrap_or(u64::MAX);
        // The estimate of the plan the browser solves: the static multigrid plan, or the modal
        // LOBPCG plan; each is the path a constrained budget selects.
        let memory = counts.and_then(|counts| match (solve, steps.as_slice()) {
            (Ok(BrowserSolve::LinearStatic), _) => estimate_static_solid_from_counts(counts)
                .ok()
                .map(|plan| (plan.memory_bytes, plan.scratch_bytes)),
            (Ok(BrowserSolve::Modal), [step]) => {
                estimate_modal_solid_from_counts(counts, step, browser_planning_policy())
                    .ok()
                    .map(|plan| (plan.memory_bytes, plan.scratch_bytes))
            }
            _ => None,
        });
        Ok(FeaExecutionPreflight {
            estimate: element_estimate(memory, authored, solve == Ok(BrowserSolve::LinearStatic)),
            browser_supported: solve.is_ok(),
            desktop_reason: solve.err(),
        })
    }
}

/// The share of the preview surface on curved patches, where quadratic elements curve, in parts
/// per million.
fn curved_parts_per_million(measure: &runmat_geometry_core::PreviewMeasure) -> u32 {
    let curved: f64 = measure
        .patches
        .iter()
        .filter(|patch| patch.radius_m.is_some())
        .map(|patch| patch.area_m2)
        .sum();
    ((curved / measure.area_m2).clamp(0.0, 1.0) * 1.0e6).ceil() as u32
}

/// `settings` with the target size times `scale` and the chordal deviation times `scale^2`.
fn coarsened(settings: &MeshingRequestSettings, scale: f64) -> MeshingRequestSettings {
    let mut settings = settings.clone();
    let target = settings.target_edge_length_m.canonical_value();
    let deviation = settings.maximum_chordal_deviation_m.canonical_value();
    settings.target_edge_length_m = runmat_types::physical::Length::new(target * scale);
    settings.maximum_chordal_deviation_m =
        runmat_types::physical::Length::new(deviation * scale * scale);
    settings
}

fn solid_mesh_size(
    measure: &runmat_geometry_core::PreviewMeasure,
    settings: &MeshingRequestSettings,
) -> Option<MeshSizeEstimate> {
    (settings.dimension == MeshDimension::Solid && settings.cross_section.is_none())
        .then(|| estimate_solid_mesh_size(measure, settings))
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate(memory: u64, scratch: u64, authored: u64) -> FeaCheckEstimate {
        FeaCheckEstimate {
            element_count: 124_318,
            node_count: 182_210,
            size_driver: MeshSizeDriver::TargetSize,
            memory_bytes: Some(memory),
            scratch_bytes: Some(scratch),
            authored_resident_bytes: authored,
            static_solid_operations: None,
        }
    }

    #[test]
    fn a_mesh_estimated_above_the_element_limit_is_noted() {
        let mesh = |tetrahedra, driver| MeshSizeEstimate {
            counts: SolidMeshCounts {
                vertices: tetrahedra / 5,
                tetrahedra,
                boundary_facets: tetrahedra / 10,
                order: runmat_meshing_core::ElementOrder::Tet4,
            },
            driver,
        };
        let limit = 10_000_000;
        assert_eq!(
            element_limit_note(mesh(26_310_000, MeshSizeDriver::WallThickness), limit).unwrap(),
            "this mesh is estimated at about 26 million tetrahedra, and a run accepts at most 10 \
             million. The estimate was made without meshing. For thin walls, a `triangles` mesh \
             with a shell section needs far fewer elements."
        );
        assert_eq!(
            element_limit_note(mesh(12_340_000, MeshSizeDriver::TargetSize), limit).unwrap(),
            "this mesh is estimated at about 12.3 million tetrahedra, and a run accepts at most \
             10 million. The estimate was made without meshing."
        );
        assert!(element_limit_note(mesh(limit, MeshSizeDriver::WallThickness), limit).is_none());
    }

    #[test]
    fn the_estimate_is_refused_against_min_of_authored_and_platform() {
        let fits = estimate(1_000, 500, u64::MAX);
        assert!(fits.browser_limit(1_000).is_none());
        assert!(fits.native_limit(1_000).is_none());
        let browser = estimate(2_000, 500, u64::MAX).browser_limit(1_000).unwrap();
        assert_eq!(browser.term, BrowserResourceTerm::EstimatedMemory);
        assert_eq!(
            (browser.required_bytes, browser.maximum_bytes),
            (Some(2_000), 1_000)
        );
        let contract = browser.resource_limit();
        assert_eq!(contract.code, super::super::BROWSER_RESOURCE_LIMIT_CODE);
        assert_eq!(contract.term, "estimated_memory");
        // The authored ceiling binds below the platform.
        let native = estimate(900, 950, 800).native_limit(4_000).unwrap();
        assert_eq!(native.code, RESOURCE_LIMIT_CODE);
        assert_eq!(
            (native.term.as_str(), native.required_bytes),
            ("estimated_memory", Some(900))
        );
        assert_eq!(native.maximum_bytes, 800);
        let scratch = estimate(500, 2_000, u64::MAX).native_limit(1_000).unwrap();
        assert_eq!(scratch.term, "estimated_scratch");
        let unknown = FeaCheckEstimate {
            memory_bytes: None,
            scratch_bytes: None,
            ..fits
        };
        assert!(unknown.browser_limit(1).is_none() && unknown.native_limit(1).is_none());
    }
}
