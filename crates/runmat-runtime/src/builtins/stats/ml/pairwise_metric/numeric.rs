//! Scale-free row normalization shared by clustering and embedding metrics.

mod direction;

pub(in crate::builtins::stats::ml) use direction::{
    DirectionError, DirectionProgress, DirectionWork,
};

#[cfg(test)]
mod tests;
