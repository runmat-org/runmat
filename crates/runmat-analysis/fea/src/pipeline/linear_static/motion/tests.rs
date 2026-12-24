use super::*;

/// A box of `cells` cubes along each axis, six tetrahedra per cube.
struct Box3 {
    nodes: Vec<Vector>,
    elements: Vec<([usize; 4], [Vector; 4])>,
}

fn block(origin: Vector, cells: [usize; 3], step: f64) -> Box3 {
    let index = |i: usize, j: usize, k: usize| i + (cells[0] + 1) * (j + (cells[1] + 1) * k);
    let mut nodes = Vec::new();
    for k in 0..=cells[2] {
        for j in 0..=cells[1] {
            for i in 0..=cells[0] {
                nodes.push([
                    origin[0] + step * i as f64,
                    origin[1] + step * j as f64,
                    origin[2] + step * k as f64,
                ]);
            }
        }
    }
    // Each cube is cut along its main diagonal, one tetrahedron per order of the axes.
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut elements = Vec::new();
    for k in 0..cells[2] {
        for j in 0..cells[1] {
            for i in 0..cells[0] {
                for order in orders {
                    let mut corner = [i, j, k];
                    let mut tet = [index(i, j, k); 4];
                    for (slot, axis) in order.into_iter().enumerate() {
                        corner[axis] += 1;
                        tet[slot + 1] = index(corner[0], corner[1], corner[2]);
                    }
                    elements.push((tet, tet.map(|node| nodes[node])));
                }
            }
        }
    }
    Box3 { nodes, elements }
}

/// Measures bodies that each move by their own field.
fn measured(bodies: &[(Box3, &dyn Fn(Vector) -> Vector)]) -> Measured {
    let mut displacement = Vec::new();
    let mut elements = Vec::new();
    for (part, (body, field)) in bodies.iter().enumerate() {
        let offset = displacement.len();
        displacement.extend(body.nodes.iter().map(|node| field(*node)));
        elements.extend(
            body.elements
                .iter()
                .map(|(nodes, positions)| (part, nodes.map(|node| node + offset), *positions)),
        );
    }
    measure(
        elements.len(),
        bodies.len(),
        &|index| Element {
            part: elements[index].0,
            nodes: &elements[index].1,
            positions: &elements[index].2,
        },
        &|node| displacement[node],
    )
}

fn judged(measured: Measured, on_connector: bool, driven: bool) -> Vec<FeaDiagnostic> {
    judge(&Movement {
        size: Some(measured.size),
        largest: measured.largest_displacement,
        nodes_turn: false,
        name: &|part| format!("`part{part}`"),
        on_connector: &|_| on_connector,
        driven: &|_| driven,
        measured,
    })
}

fn codes(warnings: &[FeaDiagnostic]) -> Vec<&str> {
    warnings.iter().map(|w| w.code.as_str()).collect()
}

/// A 100 × 10 × 10 mm bar.
fn bar() -> Box3 {
    block([0.0; 3], [20, 2, 2], 0.005)
}

const BAR_SIZE: f64 = 0.100_995_049_383_620_79;

/// A turn about z through the origin, plus a stretch along x.
fn hinge(angle: f64, strain: f64) -> impl Fn(Vector) -> Vector {
    move |[x, y, _]| [-angle * y + strain * x, angle * x, 0.0]
}

#[test]
fn rigid_fit_separates_a_known_turn_from_a_known_strain() {
    // u = 0.05 (−y, x, 0) + 1e-6 x.
    let field = |[x, y, z]: Vector| [-0.05 * y + 1.0e-6 * x, 0.05 * x + 1.0e-6 * y, 1.0e-6 * z];
    let body = measured(&[(bar(), &field)]).parts[0];
    assert!((body.volume - 1.0e-5).abs() < 1.0e-18);
    assert!((body.turn - 0.05).abs() < 1.0e-12);
    assert!(body.turns);
    assert_eq!(dominant_axis(body.direction), Some('z'));
    let far_corner = 0.05 * (0.1_f64.powi(2) + 0.01_f64.powi(2)).sqrt();
    assert!((body.block_motion - far_corner).abs() < 2.0e-7);
    // The remainder is the strain times the distance from the centroid.
    let trace_radius = body.shape_rms / 1.0e-6;
    assert!((0.028..0.031).contains(&trace_radius), "{trace_radius}");
}

#[test]
fn principal_strain_matches_known_eigenvalues() {
    // Eigenvalues 0.1, -0.2 and 0.1, turned about z by 30 degrees, then a simple shear.
    let (sine, cosine) = 30.0_f64.to_radians().sin_cos();
    let strain = |[x, y, z]: Vector| {
        let (a, b) = (cosine * x + sine * y, -sine * x + cosine * y);
        let (ua, ub) = (0.1 * a, -0.2 * b);
        [cosine * ua - sine * ub, sine * ua + cosine * ub, 0.1 * z]
    };
    let slightly_more = |p: Vector| strain(p).map(|value| 1.001 * value);
    let body = measured(&[(bar(), &slightly_more)]).parts[0];
    assert!((body.strained_volume - body.volume).abs() < 1.0e-15);
    let slightly_less = |p: Vector| strain(p).map(|value| 0.999 * value);
    let body = measured(&[(bar(), &slightly_less)]).parts[0];
    assert_eq!(body.strained_volume, 0.0);
    assert!((body.soft_volume - body.volume).abs() < 1.0e-15);
    let shear = |[_, y, _]: Vector| [0.0498 * y, 0.0, 0.0];
    let body = measured(&[(bar(), &shear)]).parts[0];
    assert_eq!(body.soft_volume, 0.0);
    let shear = |[_, y, _]: Vector| [0.0502 * y, 0.0, 0.0];
    let body = measured(&[(bar(), &shear)]).parts[0];
    assert!((body.soft_volume - body.volume).abs() < 1.0e-15);
}

#[test]
fn a_bar_turning_on_a_soft_foundation_is_named_as_a_block() {
    let warnings = judged(measured(&[(bar(), &hinge(0.05, 1.0e-6))]), true, false);
    assert_eq!(codes(&warnings), [BLOCK_MOTION_CODE]);
    assert_eq!(warnings[0].severity, FeaDiagnosticSeverity::Warning);
    assert_eq!(
        warnings[0].message,
        "`part0` moves 5.02 mm as one block, turning about z, and hardly changes shape. That is \
         expected for a soft mount. If `part0` should be held firmly, check its supports and the \
         stiffness of whatever holds it."
    );
}

#[test]
fn block_motion_needs_the_movement_the_ratio_and_a_soft_support() {
    let turn = |movement: f64| movement * BAR_SIZE / 0.1_f64.hypot(0.01);
    let warn = |angle: f64, strain: f64, connector: bool, driven: bool| {
        judged(
            measured(&[(bar(), &hinge(angle, strain))]),
            connector,
            driven,
        )
        .len()
    };
    assert_eq!(warn(turn(0.0251), 1.0e-6, true, false), 1);
    // Just below 2.5 % of the model's size, where working mounts are.
    assert_eq!(warn(turn(0.0249), 1.0e-6, true, false), 0);
    // The bar changes shape by more than a hundredth of its motion.
    assert_eq!(warn(turn(0.0251), 2.0e-3, true, false), 0);
    // Nothing soft holds it, and a prescribed displacement moves it.
    assert_eq!(warn(turn(0.0251), 1.0e-6, false, false), 0);
    assert_eq!(warn(turn(0.0251), 1.0e-6, true, true), 0);
}

#[test]
fn a_plate_on_a_squashed_pad_names_the_plate_once() {
    let plate = || block([0.0, 0.0, 0.02], [10, 10, 1], 0.01);
    let pad = || block([0.0; 3], [10, 10, 2], 0.01);
    let judge_pad = |strain: f64| {
        let sink = move |_: Vector| [0.0, 0.0, -strain * 0.02];
        let squash = move |[_, _, z]: Vector| [0.0, 0.0, -strain * z];
        judged(
            measured(&[(plate(), &sink), (pad(), &squash)]),
            false,
            false,
        )
    };
    // 30 % strain of the pad is large as well, but it has the same cause.
    let warnings = judge_pad(0.3);
    assert_eq!(codes(&warnings), [BLOCK_MOTION_CODE]);
    assert!(warnings[0].message.starts_with(
        "`part0` moves 6.00 mm as one block, sliding along z, and hardly changes shape."
    ));
    assert!(warnings[0].message.ends_with(
        "The movement is also too large for this study, which assumes small movements."
    ));
    // The pad is thin, so 12 % strain moves the plate 1.7 % of the model's size: silent.
    assert_eq!(judge_pad(0.12), []);
}

/// A steel footing on loose soil and a plate on a very soft pad move as blocks 147 000 and
/// 734 000 times more than they change shape, by 0.70 % and 0.98 % of the model's size. Only the
/// size of the movement keeps them silent, so each is held on both sides of that limit.
#[test]
fn a_footing_on_loose_soil_and_a_plate_on_a_soft_pad_warn_only_past_the_movement_limit() {
    let footing = |share: f64| {
        let body = block([0.0; 3], [10, 10, 2], 0.1);
        let size = 2.04_f64.sqrt();
        let sink = share * size;
        // The bending that leaves the measured ratio: a dish of zero mean over the footing.
        let dish = sink / 147_000.0;
        let field =
            move |[x, _, _]: Vector| [0.0, 0.0, -sink + dish * (std::f64::consts::TAU * x).cos()];
        let measured = measured(&[(body, &field)]);
        if share > BLOCK_MOVEMENT {
            // Below the limit the rigid fit is not made.
            let ratio = measured.parts[0].block_rms / measured.parts[0].shape_rms;
            assert!((1.0e5..1.0e6).contains(&ratio), "{ratio}");
        }
        judged(measured, true, false)
    };
    assert_eq!(footing(0.0070), []);
    assert_eq!(footing(0.0249), []);
    assert_eq!(codes(&footing(0.0251)), [BLOCK_MOTION_CODE]);

    let plate = |share: f64| {
        let size = (0.02_f64 + 0.03 * 0.03).sqrt();
        let sink = share * size;
        let bend = sink / 734_000.0;
        let plate = move |[x, _, _]: Vector| {
            [
                0.0,
                0.0,
                -sink + bend * (20.0 * std::f64::consts::PI * x).cos(),
            ]
        };
        let pad = move |[_, _, z]: Vector| [0.0, 0.0, -sink * z / 0.02];
        judged(
            measured(&[
                (block([0.0, 0.0, 0.02], [10, 10, 1], 0.01), &plate),
                (block([0.0; 3], [10, 10, 2], 0.01), &pad),
            ]),
            false,
            false,
        )
    };
    assert_eq!(plate(0.0098), []);
    assert_eq!(plate(0.0249), []);
    assert_eq!(codes(&plate(0.0251)), [BLOCK_MOTION_CODE]);
}

#[test]
fn a_part_carried_by_a_bending_arm_and_a_part_at_rest_are_not_named() {
    // The arm bends to a tip slope of 0.2 rad with a strain of 1 %; the carried part follows it.
    let arm = |[x, _, z]: Vector| [-2.0 * x * (z - 0.005), 0.0, x * x];
    let carried = |[x, _, z]: Vector| [-0.2 * (z - 0.005), 0.0, 0.01 + 0.2 * (x - 0.1)];
    let rest = |_: Vector| [0.0; 3];
    let parts = measured(&[
        (bar(), &arm),
        (block([0.1, 0.0, 0.0], [2, 2, 2], 0.005), &carried),
        (block([0.0, 0.1, 0.0], [2, 2, 2], 0.005), &rest),
    ]);
    assert!(parts.parts[1].moves_as_block(parts.size));
    assert!(!parts.parts[2].moves_as_block(parts.size));
    assert_eq!(judged(parts, false, false), []);
}

#[test]
fn a_bending_strip_warns_from_a_tip_slope_near_three_tenths() {
    // Constant curvature: the local rotation is the slope, which grows linearly to the tip, so
    // the last twentieth of the strip passes 0.3 rad at a tip slope of about 0.32.
    let bend = |slope: f64| {
        let curvature = slope / 0.1;
        measured(&[(bar(), &move |[x, _, z]: Vector| {
            [-curvature * x * (z - 0.005), 0.0, 0.5 * curvature * x * x]
        })])
    };
    assert_eq!(judged(bend(0.30), false, false), []);
    let warnings = judged(bend(0.36), false, false);
    assert_eq!(codes(&warnings), [LARGE_MOVEMENT_CODE]);
    assert!(
        warnings[0]
            .message
            .starts_with("The largest movement is 18.")
            && warnings[0].message.ends_with(
                "`part0` turns by more than 17 degrees in places. This study assumes small \
                 movements, so its displacements and stresses can be several percent off, or \
                 far more. Check the loads, units and material."
            ),
        "{}",
        warnings[0].message
    );
}

#[test]
fn a_stretched_part_and_turning_shell_nodes_are_large_movement() {
    let warn = |strain: f64| {
        judged(
            measured(&[(bar(), &move |[x, _, _]: Vector| [strain * x, 0.0, 0.0])]),
            false,
            false,
        )
    };
    assert_eq!(warn(0.19), []);
    let warnings = warn(0.21);
    assert_eq!(codes(&warnings), [LARGE_MOVEMENT_CODE]);
    assert!(warnings[0]
        .message
        .contains("`part0` is strained by more than 20 % in places."));

    let shell = |nodes_turn: bool| {
        judge(&Movement {
            measured: measured(&[]),
            size: None,
            largest: 0.0201,
            nodes_turn,
            name: &|_| unreachable!("no solid part"),
            on_connector: &|_| false,
            driven: &|_| false,
        })
    };
    assert_eq!(shell(false), []);
    let warnings = shell(true);
    assert_eq!(codes(&warnings), [LARGE_MOVEMENT_CODE]);
    assert!(warnings[0].message.starts_with(
        "The largest movement is 20.1 mm. The structure turns by more than 17 degrees in places."
    ));
}

#[test]
fn separate_causes_give_one_warning_each() {
    let strip = |[x, _, z]: Vector| [-5.0 * x * (z - 0.0025), 0.0, 2.5 * x * x];
    let parts = measured(&[
        (bar(), &hinge(0.1, 1.0e-6)),
        (block([0.0, 0.1, 0.0], [40, 2, 2], 0.0025), &strip),
    ]);
    let warnings = judged(parts, true, false);
    assert_eq!(codes(&warnings), [BLOCK_MOTION_CODE, LARGE_MOVEMENT_CODE]);
    assert!(warnings[1].message.contains("`part1` turns"));
}

#[test]
fn messages_stay_within_the_reserved_diagnostic_size() {
    let body = Body {
        block_motion: 1.234_567e-12,
        direction: [1.0; 3],
        ..Body::default()
    };
    let name = format!("`{}…`", "é".repeat(NAME_CHARACTERS));
    let block = block_message(&name, &body, usize::MAX, true);
    let large = large_movement_message(
        1.234_567e300,
        Some(1.0e-300),
        &LargeMovement::Rotation.sentence(&name),
    );
    assert!(
        block.len() <= 1024 && large.len() <= 1024,
        "{} {}",
        block.len(),
        large.len()
    );
}

/// Meshes give a part its own region and keep the solid it comes from as provenance; the study
/// assigns its material to that solid.
#[test]
fn a_part_is_named_by_the_region_the_study_assigns_its_material_to() {
    use runmat_geometry_core::PersistentEntityKind::{Region, Solid};
    let entity = |kind, id: &str| {
        PersistentEntityId::new(kind, id.into(), vec!["root".into(), "0:1:1:1".into()])
    };
    let mut model =
        crate::fixtures::fixture_model(crate::fixtures::FixtureId::CantileverLinearStatic);
    let mut target = PropertyRegionTarget::solid("bar");
    target
        .bind_resolved_entities(vec![entity(Solid, "bar_solid")])
        .unwrap();
    model.material_assignments.truncate(1);
    model.material_assignments[0].target = target;
    let regions = [entity(Region, "one"), entity(Region, "two")];
    let solids = [[entity(Solid, "bar_solid")], [entity(Solid, "other")]];
    let parts = [0, 1].map(|part| Part {
        region: &regions[part],
        provenance: &solids[part],
    });
    assert_eq!(part_name(&model, &parts, 0), "`bar`");
    assert_eq!(part_name(&model, &parts, 1), "one of the parts");
    model.material_assignments[0].target = PropertyRegionTarget::all_solids();
    assert_eq!(part_name(&model, &parts[..1], 0), "the part");

    let body = Body {
        block_motion: 0.005,
        ..Body::default()
    };
    let message = block_message("the part", &body, 0, false);
    assert!(
        message.starts_with("The part moves 5.00 mm as one block, sliding, and hardly")
            && message.contains("If the part should be held firmly"),
        "{message}"
    );
}
