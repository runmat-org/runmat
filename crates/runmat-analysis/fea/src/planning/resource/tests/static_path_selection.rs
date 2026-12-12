//! The automatic static path choice between the elastic rigidity plan and the factorization
//! plan, from each plan's requested bytes and the effective ceiling.
//!
//! On every cantilever mesh the qualification tests build, the elastic plan asks for no more
//! than the factorization (both sit on the same floor on the smallest meshes), so a ceiling
//! that admits only the factorization comes from no real mesh. These candidates state the
//! requested bytes directly.

use crate::planning::resource::{
    preflight::{select_automatic_static_plan, StaticPlanRequest},
    ResourcePlanningError, RESIDENT_MEMORY_RESOURCE,
};

#[derive(Debug, PartialEq, Eq)]
struct Candidate {
    path: &'static str,
    memory: u64,
    scratch: u64,
}

impl StaticPlanRequest for Candidate {
    fn requested_bytes(&self) -> (u64, u64) {
        (self.memory, self.scratch)
    }
}

fn elastic(memory: u64, scratch: u64) -> Result<Candidate, ResourcePlanningError> {
    Ok(Candidate {
        path: "elastic",
        memory,
        scratch,
    })
}

fn factorization(memory: u64) -> Result<Candidate, ResourcePlanningError> {
    Ok(Candidate {
        path: "factorization",
        memory,
        scratch: 0,
    })
}

fn chosen(result: Result<Candidate, ResourcePlanningError>) -> &'static str {
    result.expect("a plan must be admitted").path
}

#[test]
fn elastic_plan_is_chosen_when_it_fits_even_if_the_factor_fits() {
    let result = select_automatic_static_plan(
        || elastic(40, 10),
        || -> Result<Candidate, ResourcePlanningError> {
            panic!("the factorization is not planned once the elastic plan fits")
        },
        100,
    );
    assert_eq!(chosen(result), "elastic");
}

#[test]
fn factorization_is_the_fallback_when_only_it_fits() {
    // Resident memory over the ceiling.
    assert_eq!(
        chosen(select_automatic_static_plan(
            || elastic(120, 10),
            || factorization(90),
            100
        )),
        "factorization"
    );
    // Scratch over the ceiling.
    assert_eq!(
        chosen(select_automatic_static_plan(
            || elastic(40, 120),
            || factorization(90),
            100
        )),
        "factorization"
    );
    // The elastic plan refused by the authored resident limit while sizing.
    assert_eq!(
        chosen(select_automatic_static_plan(
            || Err(ResourcePlanningError::AccuracyCeiling {
                resource: RESIDENT_MEMORY_RESOURCE,
                required: 120,
                maximum: 100,
            }),
            || factorization(90),
            100
        )),
        "factorization"
    );
    // Another authored limit refuses the elastic plan; the factorization still fits.
    assert_eq!(
        chosen(select_automatic_static_plan(
            || Err(ResourcePlanningError::AccuracyCeiling {
                resource: "samples",
                required: 2,
                maximum: 1,
            }),
            || factorization(90),
            100
        )),
        "factorization"
    );
}

#[test]
fn neither_plan_fitting_names_both_requirements_or_the_binding_limit() {
    assert!(matches!(
        select_automatic_static_plan(|| elastic(120, 130), || factorization(150), 100),
        Err(ResourcePlanningError::StaticSolveCeiling {
            factorization_resident_bytes: Some(150),
            multigrid_resident_bytes: 120,
            multigrid_scratch_bytes: Some(130),
            maximum: 100,
        })
    ));
    assert!(matches!(
        select_automatic_static_plan(
            || Err(ResourcePlanningError::AccuracyCeiling {
                resource: "samples",
                required: 2,
                maximum: 1,
            }),
            || factorization(150),
            100
        ),
        Err(ResourcePlanningError::AccuracyCeiling {
            resource: "samples",
            ..
        })
    ));
}
