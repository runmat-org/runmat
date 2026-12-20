//! Shape-manipulation builtins (reshape, squeeze, permute, …).

pub(crate) mod blkdiag;
pub(crate) mod cat;
pub(crate) mod circshift;
pub(crate) mod diag;
pub(crate) mod flip;
pub(crate) mod fliplr;
pub(crate) mod flipud;
mod error;
mod gpu_reshape;
mod sparse_shape;
mod triangular_character;
#[cfg(test)]
mod structural_provider_tests;
pub(crate) mod horzcat;
pub(crate) mod ipermute;
pub(crate) mod kron;
pub(crate) mod paddata;
pub(crate) mod permute;
pub(crate) mod repelem;
pub(crate) mod repmat;
pub(crate) mod reshape;
pub(crate) mod temporal;
pub(crate) mod rot90;
pub(crate) mod shiftdim;
pub(crate) mod squeeze;
pub(crate) mod toeplitz;
pub(crate) mod tril;
pub(crate) mod triu;
pub(crate) mod vertcat;
