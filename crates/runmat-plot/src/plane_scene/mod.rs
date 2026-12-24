//! Flat drawings: boards, schematics and drawing sheets.
//!
//! [`plane::Plane`] holds a drawing and what the host shows about it, and answers what lies under a
//! point. [`plane::Plane::frame`] works out what one view draws; [`gpu::PlanePainter`] and
//! [`cpu::CpuPainter`] both paint that. Nothing here names a canvas, a page or a style sheet, so
//! every host (browser, desktop window, phone) calls it the same way.

pub mod batch;
pub mod cpu;
mod fill;
pub mod frame;
pub mod gpu;
pub mod pick;
pub mod plane;
pub mod state;
pub mod style;
#[cfg(runmat_plot_surface)]
pub mod surface;
pub mod text;

#[cfg(test)]
mod tests;
