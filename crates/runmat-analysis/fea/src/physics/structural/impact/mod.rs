//! Explicit dynamics for drop and impact: central differences with lumped mass, finite strain,
//! rate-dependent metal plasticity, contact with a rigid floor and between parts.
//!
//! The solver takes and returns plain values ([`ImpactModel`], [`ImpactSnapshot`]). It follows
//! elastic waves, so its step is the time a wave needs to cross the smallest element.
//! Materials deform and flow; they do not fracture.

mod block;
mod contact;
mod element;
mod integrate;
mod layout;
pub mod material;
mod model;
mod nodal_volume;
mod nodes;
mod scaling;
mod surface;
mod tensor;
#[cfg(test)]
mod tests;

pub use integrate::{solve, ImpactObserver};
pub use model::{
    EnergyBalance, HeldNode, ImpactControls, ImpactElements, ImpactError, ImpactHistoryPoint,
    ImpactInterface, ImpactModel, ImpactSnapshot, ImpactSummary, InterfaceLaw, RigidFloor,
    SurfaceFace,
};
