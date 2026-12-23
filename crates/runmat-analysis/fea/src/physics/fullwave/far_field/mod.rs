//! Near-to-far-field transform and antenna quantities.
//!
//! The layer of elements just inside the boundary of `FullWaveProblem::flux_region` carries
//! equivalent currents, a smooth form of the Huygens surface currents J = n̂ × H and
//! M = −n̂ × E (`currents::equivalent_currents`). Their radiation vectors N and L give the far zone
//! (Balanis, *Antenna Theory*, 4th ed., §12.3, with exp(+iωt)):
//!
//! r e^{ikr} E = −(ik/4π) [ η (N − r̂ (r̂·N)) + (L × r̂) ].
//!
//! The transform uses the free-space Green's function, so that layer must be vacuum.
//! Planes that cut the model are declared as `SymmetryPlane`s and enter as images of the
//! equivalent currents. A plane is either a symmetry of the full structure or a physical
//! infinite ground. A ground is a conductor, so nothing radiates behind it.
//!
//! All powers here are for the full structure: the modelled powers times the number of
//! symmetric copies.
mod currents;
mod pattern;
mod quantities;

pub use currents::{PlaneRole, SymmetryPlane, WallKind};
pub use pattern::{FarField, FarFieldFrame, FarFieldPattern};
pub use quantities::{
    axial_ratio_and_tilt, envelope_correlation_from_s, ludwig3, AntennaPowers, Polarization,
};
