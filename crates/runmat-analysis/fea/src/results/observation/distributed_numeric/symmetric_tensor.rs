//! Scalars of a real symmetric tensor stored `[xx, yy, zz, xy, yz, zx]`.
use super::principal_extrema;

pub(super) fn symmetric_von_mises([xx, yy, zz, xy, yz, zx]: [f64; 6]) -> f64 {
    let normal = 0.5 * ((xx - yy).powi(2) + (yy - zz).powi(2) + (zz - xx).powi(2));
    (normal + 3.0 * (xy * xy + yz * yz + zx * zx)).sqrt()
}

/// One scalar of a real symmetric tensor stored `[xx, yy, zz, xy, yz, zx]`: its von Mises
/// equivalent, largest or smallest principal value, trace, or hydrostatic part (trace / 3).
/// `None` for a component that is not a scalar of a symmetric tensor.
pub fn symmetric_tensor_scalar(
    tensor: [f64; 6],
    component: runmat_analysis_core::ObservationComponent,
) -> Option<f64> {
    use runmat_analysis_core::ObservationComponent as C;
    match component {
        C::VonMises => Some(symmetric_von_mises(tensor)),
        C::MaximumPrincipal => Some(principal_extrema(tensor)[1]),
        C::MinimumPrincipal => Some(principal_extrema(tensor)[0]),
        C::Trace => Some(tensor[0] + tensor[1] + tensor[2]),
        C::Hydrostatic => Some((tensor[0] + tensor[1] + tensor[2]) / 3.0),
        _ => None,
    }
}
