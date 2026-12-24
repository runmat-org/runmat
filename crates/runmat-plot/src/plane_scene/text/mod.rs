//! Text of flat drawings.
//!
//! Letters are drawn straight from their outlines. For each pixel the fragment shader works out how
//! much of the pixel's square the letter covers, so text is exact at every size, stretch and
//! rotation, and zooming builds no atlas. [`coverage`] is the same sum on the CPU; the two must
//! agree.

pub mod coverage;
pub mod font;
pub mod layout;
mod merge;
pub mod picture;

#[cfg(test)]
mod tests;
