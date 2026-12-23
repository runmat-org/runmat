//! Scalars and tractions of a real symmetric tensor in the order fields are published in:
//! `[xx, yy, zz, yz, xz, xy]`.

use runmat_analysis_core::ObservationQuantity;

pub(super) fn symmetric_von_mises([xx, yy, zz, yz, xz, xy]: [f64; 6]) -> f64 {
    let normal = 0.5 * ((xx - yy).powi(2) + (yy - zz).powi(2) + (zz - xx).powi(2));
    (normal + 3.0 * (xy * xy + yz * yz + xz * xz)).sqrt()
}

fn is_strain(quantity: ObservationQuantity) -> bool {
    matches!(
        quantity,
        ObservationQuantity::Strain | ObservationQuantity::PlasticStrain
    )
}

/// The tensor a published six-component field represents. Strain and plastic strain are published
/// with engineering shear (twice the tensor component); every other quantity already holds tensor
/// components.
pub(super) fn published_tensor(quantity: ObservationQuantity, value: [f64; 6]) -> [f64; 6] {
    let [xx, yy, zz, yz, xz, xy] = value;
    if is_strain(quantity) {
        [xx, yy, zz, 0.5 * yz, 0.5 * xz, 0.5 * xy]
    } else {
        value
    }
}

/// One scalar of a published real symmetric tensor `[xx, yy, zz, yz, xz, xy]`: its von Mises
/// equivalent, largest or smallest principal value, trace, or hydrostatic part (trace / 3).
/// The equivalent of a stress is `sqrt(3/2 s:s)` and that of a strain is `sqrt(2/3 e:e)`, with `s`
/// and `e` the deviators, so uniaxial stress and isochoric uniaxial strain return their axial value.
/// `None` for a component that is not a scalar of a symmetric tensor.
pub fn symmetric_tensor_scalar(
    quantity: ObservationQuantity,
    value: [f64; 6],
    component: runmat_analysis_core::ObservationComponent,
) -> Option<f64> {
    use runmat_analysis_core::ObservationComponent as C;
    let tensor = published_tensor(quantity, value);
    match component {
        C::VonMises if is_strain(quantity) => Some(symmetric_von_mises(tensor) * 2.0 / 3.0),
        C::VonMises => Some(symmetric_von_mises(tensor)),
        C::MaximumPrincipal => Some(principal_extrema(tensor)[1]),
        C::MinimumPrincipal => Some(principal_extrema(tensor)[0]),
        C::Trace => Some(tensor[0] + tensor[1] + tensor[2]),
        C::Hydrostatic => Some((tensor[0] + tensor[1] + tensor[2]) / 3.0),
        _ => None,
    }
}

/// Smallest and largest principal value of a symmetric tensor in the published component order.
pub(super) fn principal_extrema([xx, yy, zz, yz, zx, xy]: [f64; 6]) -> [f64; 2] {
    let off_diagonal = xy * xy + yz * yz + zx * zx;
    if off_diagonal == 0.0 {
        return [xx.min(yy).min(zz), xx.max(yy).max(zz)];
    }
    let mean = (xx + yy + zz) / 3.0;
    let scale =
        (((xx - mean).powi(2) + (yy - mean).powi(2) + (zz - mean).powi(2) + 2.0 * off_diagonal)
            / 6.0)
            .sqrt();
    if scale == 0.0 {
        return [mean, mean];
    }
    let bxx = (xx - mean) / scale;
    let byy = (yy - mean) / scale;
    let bzz = (zz - mean) / scale;
    let bxy = xy / scale;
    let byz = yz / scale;
    let bzx = zx / scale;
    let determinant = bxx * byy * bzz + 2.0 * bxy * byz * bzx
        - bxx * byz * byz
        - byy * bzx * bzx
        - bzz * bxy * bxy;
    let angle = (0.5 * determinant).clamp(-1.0, 1.0).acos() / 3.0;
    let first = mean + 2.0 * scale * angle.cos();
    let third = mean + 2.0 * scale * (angle + 2.0 * std::f64::consts::PI / 3.0).cos();
    [third.min(first), third.max(first)]
}

/// Traction integral of a stress in the published component order.
pub(super) fn stress_traction([xx, yy, zz, yz, zx, xy]: [f64; 6], area: [f64; 3]) -> [f64; 3] {
    [
        xx * area[0] + xy * area[1] + zx * area[2],
        xy * area[0] + yy * area[1] + yz * area[2],
        zx * area[0] + yz * area[1] + zz * area[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::{principal_extrema, stress_traction, symmetric_tensor_scalar};
    use runmat_analysis_core::{ObservationComponent, ObservationQuantity};

    /// Pure shear `g` in one plane has principal strains -+g/2, and principal stresses -+t for a
    /// shear stress t. Strain stores engineering shear, stress stores the tensor component.
    #[test]
    fn strain_scalars_read_engineering_shear() {
        for shear in 3..6 {
            let mut value = [0.0; 6];
            value[shear] = 0.004;
            for (quantity, expected, equivalent) in [
                (ObservationQuantity::Strain, 0.002, 0.004 / 3.0_f64.sqrt()),
                (
                    ObservationQuantity::PlasticStrain,
                    0.002,
                    0.004 / 3.0_f64.sqrt(),
                ),
                (ObservationQuantity::Stress, 0.004, 0.004 * 3.0_f64.sqrt()),
            ] {
                let scalar =
                    |component| symmetric_tensor_scalar(quantity, value, component).unwrap();
                assert!((scalar(ObservationComponent::MaximumPrincipal) - expected).abs() < 1e-15);
                assert!((scalar(ObservationComponent::MinimumPrincipal) + expected).abs() < 1e-15);
                let von_mises = scalar(ObservationComponent::VonMises);
                assert!((von_mises - equivalent).abs() < 1e-15);
            }
        }
        let isochoric = [0.003, -0.0015, -0.0015, 0.0, 0.0, 0.0];
        let equivalent = symmetric_tensor_scalar(
            ObservationQuantity::PlasticStrain,
            isochoric,
            ObservationComponent::VonMises,
        );
        assert!((equivalent.unwrap() - 0.003).abs() < 1e-15);
    }

    #[test]
    fn traction_reads_shear_in_the_published_component_order() {
        let stress = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(stress_traction(stress, [1.0, 0.0, 0.0]), [1.0, 6.0, 5.0]);
        assert_eq!(stress_traction(stress, [0.0, 1.0, 0.0]), [6.0, 2.0, 4.0]);
        assert_eq!(stress_traction(stress, [0.0, 0.0, 1.0]), [5.0, 4.0, 3.0]);
    }

    #[test]
    fn principal_extrema_match_diagonal_and_rotated_symmetric_tensors() {
        assert_eq!(
            principal_extrema([3.0, -2.0, 1.0, 0.0, 0.0, 0.0]),
            [-2.0, 3.0]
        );
        let [minimum, maximum] = principal_extrema([2.0, 2.0, 1.0, 0.0, 0.0, 1.0]);
        assert!((minimum - 1.0).abs() < 1e-12);
        assert!((maximum - 3.0).abs() < 1e-12);
    }

    /// Bending with shear in one plane at a time: with normal stress `s` along the first axis of
    /// the plane and shear `t` in it, the principal values are `s/2 -+ sqrt(s^2/4 + t^2)`. Every
    /// plane has its own place in the published order xx, yy, zz, yz, xz, xy.
    #[test]
    fn principal_extrema_read_shear_in_the_published_component_order() {
        let (s, t) = (3.0_f64, 2.0_f64);
        let half = (0.25 * s * s + t * t).sqrt();
        for (normal, shear) in [(1, 5), (2, 3), (0, 4)] {
            let mut tensor = [0.0; 6];
            tensor[normal] = s;
            tensor[shear] = t;
            let [minimum, maximum] = principal_extrema(tensor);
            assert!((minimum - (0.5 * s - half)).abs() < 1e-12, "{tensor:?}");
            assert!((maximum - (0.5 * s + half)).abs() < 1e-12, "{tensor:?}");
        }
    }
}
