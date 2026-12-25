//! Material stiffness of a tetrahedron whose elastic coefficients change inside the element.
//!
//! Straight-sided elements use the fifteen-point rule, exact for a modulus linear in a quadratic
//! temperature. Curved Tet10 elements use the tensor rule that the shared validity rule converged
//! to, so the elements accepted here are the ones accepted with constant coefficients.
use runmat_meshing_core::{ElementOrder, Tet10StiffnessRule};
use runmat_simulation_usage::{LedgerError, OperationCount, UsageCategory, UsageContext};

use super::{material::SolidMaterialError, SolidMaterial};
use crate::topology::quadrature::{
    tensor_tetrahedron_rule, visit_volume_rule, volume_rule_work, GAUSS_LEGENDRE_SIXTEEN_UNIT,
    GAUSS_LEGENDRE_TWELVE_UNIT, KEAST_FIFTEEN,
};

#[derive(Debug, thiserror::Error)]
pub(crate) enum VaryingStiffnessError {
    #[error(transparent)]
    Property(#[from] runmat_analysis_core::TemperaturePropertyError),
    #[error(transparent)]
    Material(#[from] SolidMaterialError),
    #[error("element numerical accounting failed: {0}")]
    Accounting(#[from] LedgerError),
    #[error("element geometry is degenerate or inverted")]
    Geometry,
}

/// Rule of a Tet4 (`None`) or of a Tet10 with this stiffness rule.
fn points(rule: Option<Tet10StiffnessRule>) -> Vec<([f64; 4], f64)> {
    match rule {
        None | Some(Tet10StiffnessRule::Affine) => KEAST_FIFTEEN.to_vec(),
        Some(Tet10StiffnessRule::GaussTwelve) => {
            tensor_tetrahedron_rule(&GAUSS_LEGENDRE_TWELVE_UNIT).collect()
        }
        Some(Tet10StiffnessRule::GaussSixteen) => {
            tensor_tetrahedron_rule(&GAUSS_LEGENDRE_SIXTEEN_UNIT).collect()
        }
    }
}

fn point_operations(nodes: u64) -> u64 {
    // The two Lame coefficients are reserved by the material (6 + 3). Each node pair forms
    // three weighted gradient products per axis pair: 9 * 6 and the gradient dot (6).
    60 * nodes * nodes
}

/// Everything one element reserves, besides the shared Tet10 validity rule.
pub(crate) fn work(
    order: ElementOrder,
    rule: Option<Tet10StiffnessRule>,
    law_operations: u64,
) -> Result<OperationCount, LedgerError> {
    let nodes = match order {
        ElementOrder::Tet4 => 4,
        ElementOrder::Tet10 => 10,
    };
    let count = points(rule).len();
    let own = (count as u64)
        .checked_mul(point_operations(nodes) + law_operations + 6 + 3)
        .ok_or(LedgerError::CountOverflow)?;
    volume_rule_work(order, count)?
        .checked_add(OperationCount::from_operations(own))
        .map_err(LedgerError::from)
}

/// `K = int B^T D(x) B dV`, with the coefficients read at each integration point's shape values.
pub(crate) fn stiffness<const D: usize>(
    order: ElementOrder,
    coordinates: &[[f64; 3]],
    rule: Option<Tet10StiffnessRule>,
    law_operations: u64,
    material_at: impl Fn(
        &[f64],
    ) -> Result<SolidMaterial, runmat_analysis_core::TemperaturePropertyError>,
) -> Result<[[f64; D]; D], VaryingStiffnessError> {
    let points = points(rule);
    let nodes = coordinates.len();
    if nodes * 3 != D {
        return Err(VaryingStiffnessError::Geometry);
    }
    let own = OperationCount::from_operations(
        points.len() as u64 * (point_operations(nodes as u64) + law_operations),
    );
    let usage = UsageContext::capture();
    let mut batch = usage
        .as_ref()
        .map(|usage| usage.ledger().reserve(UsageCategory::Assembly, own))
        .transpose()?;
    let mut matrix = [[0.0_f64; D]; D];
    let mut failure = None;
    visit_volume_rule(order, coordinates, points, |point| {
        if failure.is_some() {
            return;
        }
        let coefficients = material_at(point.shape_values())
            .map_err(VaryingStiffnessError::from)
            .and_then(|material| Ok((material.lame_lambda_pa()?, material.shear_modulus_pa()?)));
        let (lambda, mu) = match coefficients {
            Ok((lambda, mu)) => (lambda * point.volume_weight_m3, mu * point.volume_weight_m3),
            Err(error) => {
                failure = Some(error);
                return;
            }
        };
        let gradients = point.physical_shape_gradients();
        for (i, left) in gradients.iter().enumerate() {
            for (j, right) in gradients.iter().enumerate().skip(i) {
                let dot = mu * (0..3).map(|c| left[c] * right[c]).sum::<f64>();
                for a in 0..3 {
                    for b in 0..3 {
                        matrix[i * 3 + a][j * 3 + b] += lambda * left[a] * right[b]
                            + mu * left[b] * right[a]
                            + if a == b { dot } else { 0.0 };
                    }
                }
            }
        }
    })?
    .ok_or(VaryingStiffnessError::Geometry)?;
    if let Some(error) = failure {
        return Err(error);
    }
    for row in 0..D {
        for column in 0..row {
            matrix[row][column] = matrix[column][row];
        }
    }
    if let Some(batch) = &mut batch {
        batch.complete(own)?;
    }
    if matrix.iter().flatten().all(|value| value.is_finite()) {
        Ok(matrix)
    } else {
        Err(VaryingStiffnessError::Geometry)
    }
}

#[cfg(test)]
mod tests;
