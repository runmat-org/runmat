use super::*;
use runmat_analysis_fea::planning::resource::estimate_static_solid_from_counts;
use runmat_meshing_core::{ElementOrder, MeshSizeDriver, SolidMeshCounts};

/// The wall-hook bracket's linear mesh at its authored size: 21,595 nodes and 111,721
/// tetrahedra, with the boundary facets Euler's relation and the fitted vertex ratio give.
const BRACKET: SolidMeshCounts = SolidMeshCounts {
    vertices: 21_595,
    tetrahedra: 111_721,
    boundary_facets: 15_920,
    order: ElementOrder::Tet4,
};
/// The bracket's mesh settings in metres: 1.5 mm target size, 0.05 mm chordal deviation.
const SETTINGS_M: (f64, f64) = (1.5e-3, 5.0e-5);
/// The 7.6 GB laptop: 3/4 of its installed memory less this app's 0.40 GB and the 0.20 GB
/// worker baseline.
const LAPTOP_BUDGET: u64 = 5_700_000_000 - 400_000_000 - 201_326_592;
const LAPTOP_BASIS: &str = "3/4 of the 7.60 GB of physical memory installed, less the 0.40 GB this app holds and the 0.20 GB an analysis worker process needs";
/// The memory the laptop had free when the bracket run started.
const LAPTOP_FREE: u64 = 1_138_061_312;

fn estimate(counts: SolidMeshCounts) -> FeaCheckEstimate {
    let plan = estimate_static_solid_from_counts(counts).unwrap();
    FeaCheckEstimate {
        element_count: counts.tetrahedra,
        node_count: counts.nodes(),
        size_driver: MeshSizeDriver::TargetSize,
        memory_bytes: Some(plan.memory_bytes),
        scratch_bytes: Some(plan.scratch_bytes),
        authored_resident_bytes: u64::MAX,
        static_solid_operations: None,
    }
}

/// The bracket's mesh refined (`scale` < 1) or coarsened (`scale` > 1): volume counts change
/// with its cube, the boundary with its square.
fn scaled(scale: f64) -> FeaCheckEstimate {
    let volume = |count: u64| ((count as f64 / scale.powi(3)).ceil() as u64).max(4);
    let surface = |count: u64| ((count as f64 / scale.powi(2)).ceil() as u64).max(4);
    estimate(SolidMeshCounts {
        vertices: volume(BRACKET.vertices).max(surface(BRACKET.boundary_facets) / 2),
        tetrahedra: volume(BRACKET.tetrahedra),
        boundary_facets: surface(BRACKET.boundary_facets),
        order: ElementOrder::Tet4,
    })
}

fn coarsened(scale: f64) -> Option<FeaCheckEstimate> {
    Some(scaled(scale))
}

fn laptop(free: u64) -> FeaMemoryBudget {
    FeaMemoryBudget::this_computer(LAPTOP_BUDGET, LAPTOP_BASIS, free)
}

/// The counted bracket estimate against the solve the laptop really planned: 923.7 MB of solve
/// workspace counted against 924 MB planned. Resident memory is counted at 408.6 MB; the
/// workspace is the larger term for a static solid and sets every tier.
#[test]
fn the_counted_bracket_workspace_matches_the_planned_solve() {
    let plan = estimate_static_solid_from_counts(BRACKET).unwrap();
    assert!(
        (900_000_000..950_000_000).contains(&plan.scratch_bytes),
        "{plan:?}"
    );
    assert!(plan.memory_bytes < plan.scratch_bytes, "{plan:?}");
}

/// Tier 1: the bracket fits the memory free on an idle laptop and runs with no message.
#[test]
fn a_study_that_fits_the_free_memory_runs_without_a_message() {
    let assessment = FeaMemoryAssessment::assess(
        estimate(BRACKET),
        &laptop(4_000_000_000),
        SETTINGS_M,
        coarsened,
    );
    assert_eq!(assessment, FeaMemoryAssessment::Fits);
}

/// Tier 2: the bracket fits the laptop's budget but its 1.33 GB (0.41 GB resident and a 0.92 GB
/// workspace) exceeds the 1.14 GB free when it ran: it runs with a heads-up warning, not an
/// error, where it was refused before.
#[test]
fn a_study_above_the_free_memory_runs_with_a_heads_up() {
    let bracket = estimate(BRACKET);
    let assessment =
        FeaMemoryAssessment::assess(bracket, &laptop(LAPTOP_FREE), SETTINGS_M, coarsened);
    let heads_up = assessment
        .heads_up()
        .expect("the bracket runs with a heads-up");
    assert!(assessment.refusal().is_none());
    assert_eq!(
        heads_up.required_bytes,
        bracket.memory_bytes.unwrap() + bracket.scratch_bytes.unwrap()
    );
    assert_eq!(heads_up.free_bytes, LAPTOP_FREE);
    assert_eq!(
        heads_up.message(),
        format!(
            "This study needs about 1.33 GB of memory and 1.14 GB is free now. Other programs are using memory, so the run may slow down. Closing them will help. This computer's memory budget is 5.10 GB: {LAPTOP_BASIS}."
        )
    );
    let diagnostic = heads_up.diagnostic();
    assert_eq!(diagnostic["severity"], "warning");
    assert_eq!(diagnostic["identifier"], MEMORY_HEADS_UP_CODE);
    let notice = heads_up.notice();
    assert_eq!(notice.code, MEMORY_HEADS_UP_CODE);
    assert_eq!(notice.budget_bytes, LAPTOP_BUDGET);
    assert_eq!(notice.free_bytes, LAPTOP_FREE);
}

/// Tier 3: a bracket meshed at about half the size exceeds the laptop's budget and is refused
/// before meshing, with what it needs against the budget and a coarser mesh that fits.
#[test]
fn a_study_above_the_budget_is_refused_before_meshing_with_a_mesh_that_fits() {
    let fine = scaled(0.5);
    let fine_settings = (SETTINGS_M.0 * 0.5, SETTINGS_M.1 * 0.25);
    let refusal = FeaMemoryRefusal::check(fine, &laptop(LAPTOP_FREE), fine_settings, |scale| {
        Some(scaled(0.5 * scale))
    })
    .unwrap_or_else(|| panic!("{fine:?} must not fit {LAPTOP_BUDGET} bytes"));
    assert_eq!(refusal.limit.code, RESOURCE_LIMIT_CODE);
    assert_eq!(refusal.limit.term, "estimated_scratch");
    assert_eq!(refusal.limit.maximum_bytes, LAPTOP_BUDGET);
    assert!(refusal.limit.required_bytes.unwrap() > LAPTOP_BUDGET);
    let suggestion = refusal.suggestion.expect("a coarser mesh fits");
    assert!(suggestion.target_size_m > fine_settings.0);
    let suggested = scaled(suggestion.target_size_m / SETTINGS_M.0);
    assert!(
        FeaMemoryRefusal::check(suggested, &laptop(LAPTOP_FREE), SETTINGS_M, coarsened).is_none()
    );
    let message = refusal.message();
    assert!(
        message.contains("and this computer can use 5.10 GB. To run it here, set target_size = "),
        "{message}"
    );
    assert!(
        message.contains("Or run it in the cloud or across several computers."),
        "{message}"
    );
    // The counts and the derivation of the budget are details, not part of the message.
    assert!(!message.contains("elements"), "{message}");
    let details = refusal.details();
    assert!(
        details.contains(&format!(
            "This computer's memory budget is 5.10 GB: {LAPTOP_BASIS}."
        )) && details.contains(&format!("about {} elements", fine.element_count))
            && details.contains(&format!(
                "suggested mesh has about {} elements",
                suggestion.element_count
            )),
        "{details}"
    );
    assert_eq!(refusal.diagnostic()["resourceLimit"]["details"], details);
    let assessment =
        FeaMemoryAssessment::assess(fine, &laptop(LAPTOP_FREE), fine_settings, |scale| {
            Some(scaled(0.5 * scale))
        });
    assert!(assessment.refusal().is_some() && assessment.heads_up().is_none());
    let error = refusal.operation_error("fea.run_study", "1", &OperationContext::new(None, None));
    assert_eq!(error.error_code, RESOURCE_LIMIT_CODE);
    assert_eq!(error.error_type, OperationErrorType::Capacity);
    assert_eq!(error.context["admitted_bytes"], LAPTOP_BUDGET.to_string());
    assert!(error.context.contains_key("suggested_target_size_m"));
    assert_eq!(error.context["details"], details);
    assert!(error.context["budget_basis"].contains("7.60 GB of physical memory installed"));
}

#[test]
fn an_authored_limit_below_the_machine_is_stated() {
    let mut bracket = estimate(BRACKET);
    bracket.authored_resident_bytes = 100_000_000;
    let refusal =
        FeaMemoryRefusal::check(bracket, &laptop(LAPTOP_FREE), SETTINGS_M, |_| None).unwrap();
    assert_eq!(refusal.limit.maximum_bytes, 100_000_000);
    assert!(refusal.suggestion.is_none());
    assert!(refusal
        .message()
        .contains("and its own memory limit is 0.10 GB."));
}

#[test]
fn the_browser_states_its_webassembly_budget_with_the_same_refusal() {
    let platform = BrowserMemoryPlatform {
        module_baseline_bytes: 16 << 20,
        device_memory_bytes: Some(1 << 29),
    };
    let budget = FeaMemoryBudget::browser(&platform);
    assert_eq!(budget.admitted_bytes, 1 << 29);
    assert_eq!(
        budget.basis,
        "the browser's WebAssembly memory limit of 4 GiB less the module's 0.02 GB of static data, within the 0.54 GB of device memory the browser reports"
    );
    assert_eq!(budget.free_bytes, None);
    let refusal = FeaMemoryRefusal::check(estimate(BRACKET), &budget, SETTINGS_M, coarsened)
        .expect("the bracket does not fit one browser instance");
    // The browser reads no free memory, so a study within its limit never gets a heads-up.
    let small = scaled(4.0);
    assert_eq!(
        FeaMemoryAssessment::assess(small, &budget, SETTINGS_M, coarsened),
        FeaMemoryAssessment::Fits
    );
    assert_eq!(refusal.limit.code, crate::BROWSER_RESOURCE_LIMIT_CODE);
    let message = refusal.message();
    let mesh = refusal.suggestion.expect("a coarser mesh fits");
    assert_eq!(
        message,
        format!(
            "This study needs about {:.2} GB of memory for its solve workspace, and this browser can use 0.54 GB. To run it here, set target_size = {} and maximum_deviation = {}. Or run it in the desktop app. These are estimates made before meshing, so the real need can differ.",
            refusal.limit.required_bytes.unwrap() as f64 / 1.0e9,
            millimetres(mesh.target_size_m),
            millimetres(mesh.maximum_deviation_m)
        )
    );
    assert!(refusal.details().contains(
        "This browser's memory budget is 0.54 GB: the browser's WebAssembly memory limit"
    ));
}

/// The refusal names the setting that would change the mesh: raising target_size does nothing to
/// a mesh the deviation of its curved faces sizes, and neither setting thickens a thin wall.
#[test]
fn a_refusal_names_what_sizes_the_mesh() {
    let refused = |driver| {
        let estimate = FeaCheckEstimate {
            size_driver: driver,
            ..scaled(0.2)
        };
        FeaMemoryRefusal::check(estimate, &laptop(LAPTOP_FREE), SETTINGS_M, |_| None).unwrap()
    };
    let deviation = refused(MeshSizeDriver::MaximumDeviation);
    // The estimate can miss in either direction, and the refusal says so.
    let message = deviation.message();
    assert!(
        message.contains("use a larger maximum_deviation")
            && message
                .ends_with("These are estimates made before meshing, so the real need can differ."),
        "{message}"
    );
    let details = deviation.details();
    assert!(
        details.contains("about half as many elements, or several times more")
            && details.contains("maximum_deviation sets the size"),
        "{details}"
    );
    let wall = refused(MeshSizeDriver::WallThickness).message();
    assert!(
        wall.contains("thin walls") && !wall.contains("use a larger target_size"),
        "{wall}"
    );
}
