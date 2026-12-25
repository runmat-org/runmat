use super::*;
use crate::assembly::elements::solid::{
    global_stiffness_matrix, tetrahedron10_global_stiffness_matrix, Tetrahedron10ElementGeometry,
    Tetrahedron4ElementGeometry,
};
use runmat_types::physical::{MassDensity, PoissonRatio, YoungsModulus};

const CORNERS: [[f64; 3]; 4] = [
    [0.1, 0.0, 0.0],
    [1.2, 0.1, 0.0],
    [0.2, 0.9, 0.1],
    [0.1, 0.2, 1.1],
];

fn material(modulus: f64) -> SolidMaterial {
    SolidMaterial {
        youngs_modulus_pa: YoungsModulus::new(modulus),
        poisson_ratio: PoissonRatio::new(0.3),
        density_kg_per_m3: MassDensity::new(7800.0),
    }
}

fn quadratic(bulge: f64) -> [[f64; 3]; 10] {
    let edges = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)];
    std::array::from_fn(|node| {
        if node < 4 {
            return CORNERS[node];
        }
        let (a, b) = edges[node - 4];
        let mut point = std::array::from_fn(|c| 0.5 * (CORNERS[a][c] + CORNERS[b][c]));
        if node == 5 {
            point[0] += bulge;
        }
        point
    })
}

fn assert_close<const D: usize>(actual: &[[f64; D]; D], expected: &[[f64; D]; D]) {
    let scale = expected
        .iter()
        .flatten()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    for (row, (a, b)) in actual.iter().zip(expected).enumerate() {
        for (column, (a, b)) in a.iter().zip(b).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-10 * scale,
                "({row}, {column}): {a:e} against {b:e}"
            );
        }
    }
}

/// With one modulus the point-wise kernel is the constant-coefficient kernel.
#[test]
fn a_uniform_modulus_reproduces_the_constant_kernels() {
    let linear = stiffness::<12>(ElementOrder::Tet4, &CORNERS, None, 0, |_| {
        Ok(material(2.0e11))
    })
    .unwrap();
    let expected = global_stiffness_matrix(
        material(2.0e11),
        Tetrahedron4ElementGeometry { nodes_m: CORNERS },
    )
    .unwrap();
    assert_close(&linear, &expected);

    for bulge in [0.0, 0.08] {
        let nodes_m = quadratic(bulge);
        let rule = runmat_meshing_core::tetrahedron10_stiffness_moments_for_category(
            &nodes_m,
            UsageCategory::Assembly,
        )
        .unwrap()
        .rule;
        assert_eq!(rule == Tet10StiffnessRule::Affine, bulge == 0.0);
        let varying = stiffness::<30>(ElementOrder::Tet10, &nodes_m, Some(rule), 0, |_| {
            Ok(material(2.0e11))
        })
        .unwrap();
        let expected = tetrahedron10_global_stiffness_matrix(
            material(2.0e11),
            Tetrahedron10ElementGeometry { nodes_m },
        )
        .unwrap();
        assert_close(&varying, &expected);
    }
}

/// Gradients are constant on a straight Tet4, so a modulus linear over the element gives the
/// stiffness at the mean of its nodal values.
#[test]
fn a_linear_modulus_on_a_straight_tet4_equals_its_mean() {
    let nodal = [1.0e11, 1.5e11, 2.0e11, 0.5e11];
    let varying = stiffness::<12>(ElementOrder::Tet4, &CORNERS, None, 0, |shapes| {
        Ok(material(shapes.iter().zip(nodal).map(|(n, e)| n * e).sum()))
    })
    .unwrap();
    let mean = global_stiffness_matrix(
        material(1.25e11),
        Tetrahedron4ElementGeometry { nodes_m: CORNERS },
    )
    .unwrap();
    assert_close(&varying, &mean);
}
