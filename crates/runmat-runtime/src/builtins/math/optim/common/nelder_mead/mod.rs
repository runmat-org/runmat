//! One Nelder-Mead mathematical owner shared by public and auxiliary search.
use super::{output_callback::OutputState, ScalarCooperation};
use crate::{BuiltinResult, RuntimeError};
mod model;
mod geometry;
mod iteration;
pub(crate) use geometry::geometry;
pub(crate) use iteration::minimize;
pub(crate) use model::{
    Controls, Events, Initial, Measurement, Oracle, OracleStop, Outcome, Point, Policy, Procedure,
    Reason,
};

#[cfg(test)]
mod tests;
