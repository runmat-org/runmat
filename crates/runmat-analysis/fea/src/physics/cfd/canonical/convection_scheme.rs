//! Discretization of the convected momentum at a face: first-order upwind plus a blended,
//! slope-limited linear-upwind correction, and the blend continuation that reaches the
//! limited linear-upwind equations from a robust start.
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// The default is the smooth-range limiter with no continuation: the γ = 1 equations from
/// the first outer iteration.
///
/// Face value of the convected velocity: the upwind cell value plus γ times the limited
/// linear-upwind correction φ ∇u·(x_f − x_c). The admitted equations always use γ = 1
/// (limited linear upwind, second order on smooth fields); γ < 1 occurs only inside a
/// [`BlendContinuation`], and a solve is accepted only at γ = 1.
///
/// The momentum operator, its Jacobian, the coupled step's frozen face velocities and the
/// recovered face forces (and with them the acceptance residuals) all read the trace through
/// [`super::limiter::convection`], so every path solves and measures the same discrete
/// equations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConvectionScheme {
    /// Slope limiter of the correction.
    pub limiter: ConvectionLimiter,
    /// Blend continuation of a steady segregated solve from rest; `None` solves at γ = 1
    /// from the first outer iteration.
    pub blend_continuation: Option<BlendContinuation>,
    /// Limiter freezing of a steady segregated solve: once its largest acceptance residual at
    /// γ = 1 has dropped this many orders of ten from the stage's first value, the convection
    /// factors stay fixed. The accepted equations are then the limited linear-upwind
    /// equations with those factors; the result retains them and recovery evaluates the same
    /// equations, with every frozen factor within [`super::limiter::FROZEN_DEVIATION`] of the
    /// limiter's own value at the accepted velocity. `None` (the default) keeps the limiter
    /// live to the end.
    ///
    /// Off by default: on the 52k- and 71k-cell tetrahedral manifolds, freezing after 3 orders
    /// left one plateau unchanged, slowed another and made a third diverge, because the stall
    /// there comes from the deferred correction itself, not from the factors switching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limiter_freeze_orders: Option<u8>,
}

/// Slope limiter of the linear-upwind correction. Both act only where the linear
/// reconstruction misses the neighbor values, so an affine field keeps its exact trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvectionLimiter {
    /// Michalak–Ollivier-Gooch cubic, weighted by the reconstruction defect relative to the
    /// extrapolated change (half strength at 10 %). Most accurate on smooth flow.
    SmoothRange,
    /// Venkatakrishnan's face function wherever the reconstruction is not affine to rounding.
    /// It limits more than the smooth-range limiter and holds the outer iteration of
    /// recirculating flow on skewed tetrahedral meshes.
    Venkatakrishnan,
}

/// Continuation in the linear-upwind blend γ for a steady segregated solve that starts from
/// rest. The outer iteration starts at γ = `initial_blend`; once the largest acceptance
/// residual of the current stage has dropped by `stage_residual_reduction` from its value at
/// the stage's first outer iteration (or meets the acceptance tolerance), γ rises by
/// `blend_increment`, up to 1. Each stage continues from the previous stage's fields. Only
/// the γ = 1 stage can be accepted, so the result solves the limited linear-upwind equations
/// to the unchanged tolerance; the continuation changes the path, not the answer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlendContinuation {
    /// γ of the first stage, in [0, 1).
    pub initial_blend: f64,
    /// Rise of γ between stages, in (0, 1].
    pub blend_increment: f64,
    /// Factor (> 1) by which a stage's largest residual drops before γ rises.
    pub stage_residual_reduction: f64,
}

impl Default for ConvectionScheme {
    fn default() -> Self {
        Self {
            limiter: ConvectionLimiter::SmoothRange,
            blend_continuation: None,
            limiter_freeze_orders: None,
        }
    }
}

impl Default for BlendContinuation {
    fn default() -> Self {
        Self {
            initial_blend: 0.5,
            blend_increment: 0.5,
            stage_residual_reduction: 1e4,
        }
    }
}

impl ConvectionScheme {
    pub(super) fn is_valid(&self) -> bool {
        self.limiter_freeze_orders
            .is_none_or(|orders| (1..=15).contains(&orders))
            && self.blend_continuation.is_none_or(|c| {
                c.initial_blend.is_finite()
                    && (0.0..1.0).contains(&c.initial_blend)
                    && c.blend_increment.is_finite()
                    && c.blend_increment > 0.0
                    && c.blend_increment <= 1.0
                    && c.stage_residual_reduction.is_finite()
                    && c.stage_residual_reduction > 1.0
            })
    }
}

impl BlendContinuation {
    /// γ of the stage after one at `blend`.
    pub(super) fn next(&self, blend: f64) -> f64 {
        (blend + self.blend_increment).min(1.0)
    }
}

/// The trace state every convection trace of a problem reads: the linear-upwind blend γ and,
/// while a steady solve or its recovery holds them, frozen limiter factors.
///
/// γ is 1 except while the problem's own segregated driver runs a [`BlendContinuation`]
/// stage; the driver writes it only between outer iterations and restores 1 when the solve
/// ends, so the problem's recovery and every later solve see the admitted equations.
///
/// Frozen factors ([`ConvectionScheme::limiter_freeze_orders`]) replace the limiter's value at the
/// current velocity in every trace (operator, Jacobian, face forces, recovery), so the
/// equations a solve accepts and the ones its recovery evaluates are the same. The guard that
/// holds them clears them when dropped.
pub(super) struct ConvectionBlend {
    blend: AtomicU64,
    frozen: RwLock<Option<Arc<Vec<[f64; 3]>>>>,
}

impl ConvectionBlend {
    pub(super) fn admitted() -> Self {
        Self {
            blend: AtomicU64::new(1.0f64.to_bits()),
            frozen: RwLock::new(None),
        }
    }

    pub(super) fn get(&self) -> f64 {
        f64::from_bits(self.blend.load(Ordering::Acquire))
    }

    /// Sets the stage blend; the returned guard restores γ = 1 when dropped.
    pub(super) fn stage(&self, blend: f64) -> StageGuard<'_> {
        self.blend.store(blend.to_bits(), Ordering::Release);
        StageGuard(self)
    }

    /// The frozen convection factors (γ φ per cell and component), if any are held.
    pub(super) fn frozen(&self) -> Option<Arc<Vec<[f64; 3]>>> {
        self.frozen
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Holds `factors` as every trace's convection factors until the guard drops.
    pub(super) fn freeze(&self, factors: Vec<[f64; 3]>) -> FreezeGuard<'_> {
        *self.frozen.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(factors));
        FreezeGuard(self)
    }
}

pub(super) struct StageGuard<'a>(&'a ConvectionBlend);

impl StageGuard<'_> {
    pub(super) fn set(&self, blend: f64) {
        self.0.blend.store(blend.to_bits(), Ordering::Release);
    }
}

impl Drop for StageGuard<'_> {
    fn drop(&mut self) {
        self.0.blend.store(1.0f64.to_bits(), Ordering::Release);
    }
}

pub(super) struct FreezeGuard<'a>(&'a ConvectionBlend);

impl Drop for FreezeGuard<'_> {
    fn drop(&mut self) {
        *self.0.frozen.write().unwrap_or_else(|e| e.into_inner()) = None;
    }
}
