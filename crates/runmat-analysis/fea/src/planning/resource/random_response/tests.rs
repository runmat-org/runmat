use super::*;

const LEVELS: u8 = 14;

fn policy(maximum_refinement_levels: u8) -> RandomResponseIntegrationPolicy {
    RandomResponseIntegrationPolicy {
        modal_damping_ratio: 0.03,
        minimum_cumulative_mass_ratio: 0.8,
        relative_variance_tolerance: 1.0e-5,
        maximum_refinement_levels,
    }
}

#[test]
fn integration_memory_does_not_scale_with_the_response_size() {
    let integration = |values, modes| {
        interval_workspace_bytes(policy(LEVELS), values, modes, 1, 8).unwrap()
            - interval_workspace_bytes(policy(1), values, modes, 1, 8).unwrap()
    };
    for modes in [2, 20, 60] {
        let small = integration(1_000, modes);
        assert!(small > 0);
        assert_eq!(small, integration(1_094_000, modes));
    }
}

#[test]
fn response_vectors_of_modes_and_finished_intervals_coexist() {
    const VALUES: u64 = 1_094_000;
    for (modes, intervals) in [(1, 1), (20, 8), (60, 1), (2, 64)] {
        let bytes = interval_workspace_bytes(policy(LEVELS), VALUES, modes, 1, intervals).unwrap();
        // Recovered modes, finished intervals, and one projected interval with its split copy.
        let held = VALUES * 8 * (modes + intervals + 2);
        assert!(bytes > held, "{modes} modes, {intervals} intervals");
        for (more_modes, more_intervals) in [(1, 0), (0, 1)] {
            let more = interval_workspace_bytes(
                policy(LEVELS),
                VALUES,
                modes + more_modes,
                1,
                intervals + more_intervals,
            )
            .unwrap();
            assert!(more - bytes >= VALUES * 8);
        }
    }
}
