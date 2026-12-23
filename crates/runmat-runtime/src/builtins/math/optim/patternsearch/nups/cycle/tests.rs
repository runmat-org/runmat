use super::*;
#[test]
fn rates_use_real_counts_scale_stably_and_never_remove_a_phase() {
    let mut cycle = Cycle::new(OptimPatternAlgorithm::Nups, false).unwrap();
    for index in 0..16 {
        assert_eq!(
            cycle.phase(),
            if index < 8 {
                Phase::Gps
            } else {
                Phase::Orthogonal
            }
        );
        assert_eq!(cycle.positive(), index % 2 == 0);
        cycle
            .advance(Some(Observation::Improved {
                change: super::super::super::poll::MeritChange {
                    before: f64::MAX,
                    after: -f64::MAX,
                },
                points: if index < 8 { 1 } else { 10 },
            }))
            .unwrap();
    }
    assert!(cycle.gps_count > 8 && cycle.gps_count <= 14);
    for _ in 0..16 {
        cycle.advance(None).unwrap();
    }
    assert_eq!(cycle.gps_count, 8);
    let mut fixed = Cycle::new(OptimPatternAlgorithm::Nups, true).unwrap();
    for _ in 0..32 {
        assert_eq!(fixed.phase(), Phase::Gps);
        fixed.advance(None).unwrap();
    }
    assert!(Cycle::new(OptimPatternAlgorithm::NupsMads, true).is_err());
    let cycle = Cycle::new(OptimPatternAlgorithm::Nups, false).unwrap();
    assert_eq!(cycle.position, 0);
    assert!(cycle.positive());
}
