//! Curves of an impact: force on the floor, acceleration of each part, energy.
use runmat_analysis_core::STANDARD_GRAVITY_M_PER_S2;
use runmat_analysis_fea::pipeline::impact::ImpactHistories;

use super::*;

const COLORS: [[f32; 3]; 8] = [
    [0.33, 0.66, 0.96],
    [0.93, 0.48, 0.26],
    [0.38, 0.75, 0.45],
    [0.73, 0.62, 0.95],
    [0.92, 0.38, 0.31],
    [0.35, 0.72, 0.88],
    [0.90, 0.72, 0.30],
    [0.60, 0.60, 0.65],
];

fn color(index: usize) -> Vec4 {
    let [r, g, b] = COLORS[index % COLORS.len()];
    Vec4::new(r, g, b, 1.0)
}

fn sizes(vectors: &[[f64; 3]]) -> Vec<f64> {
    vectors
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .collect()
}

pub(super) fn figures(impact: &ImpactHistories) -> Vec<AnalysisGeneratedFigure> {
    let times_ms: Vec<f64> = impact.times_s.iter().map(|time| time * 1e3).collect();
    let curves = |rows: Vec<(String, Vec<f64>)>| {
        rows.into_iter()
            .enumerate()
            .map(|(index, (name, values))| (name, times_ms.clone(), values, color(index)))
            .collect::<Vec<_>>()
    };
    let figure = |title, label, rows| {
        line_figure(
            AnalysisGeneratedFigureKind::Trend,
            title,
            "Time (ms)",
            label,
            curves(rows),
            Vec::new(),
            false,
        )
    };
    let mut forces = vec![("Floor".to_string(), sizes(&impact.floor_force_n))];
    forces.extend(
        impact
            .interfaces
            .iter()
            .map(|interface| (interface.name.clone(), sizes(&interface.force_n))),
    );
    // The parts with the largest accelerations; every part's history is in the results.
    let mut parts: Vec<(String, Vec<f64>)> = impact
        .bodies
        .iter()
        .map(|body| {
            let in_g = sizes(&body.acceleration_m_per_s2)
                .into_iter()
                .map(|value| value / STANDARD_GRAVITY_M_PER_S2)
                .collect();
            (body.name.clone(), in_g)
        })
        .collect();
    let peak = |values: &[f64]| values.iter().copied().fold(0.0, f64::max);
    parts.sort_by(|a, b| peak(&b.1).total_cmp(&peak(&a.1)));
    parts.truncate(COLORS.len());
    let energy = &impact.energy;
    vec![
        figure("Contact force", "Force (N)", forces),
        figure("Part acceleration", "Acceleration (g)", parts),
        figure(
            "Energy balance",
            "Energy (J)",
            vec![
                ("Kinetic".into(), energy.kinetic_j.clone()),
                ("Elastic".into(), energy.elastic_j.clone()),
                ("Plastic".into(), energy.plastic_j.clone()),
                ("Viscous".into(), energy.viscous_j.clone()),
                ("Damping".into(), energy.damping_j.clone()),
                ("Contact".into(), energy.contact_j.clone()),
                ("Friction".into(), energy.friction_j.clone()),
                ("Residual".into(), energy.residual_j.clone()),
            ],
        ),
    ]
}
