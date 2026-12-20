//! Index-only poll permutations under the original ordered random stream.
use super::super::buffer;
use crate::builtins::{common::random, math::optim::common::ScalarCooperation};
use crate::BuiltinResult;
use runmat_builtins::OptimPatternOrder;

pub(super) enum Order {
    Consecutive,
    Random(Vec<usize>),
}
impl Order {
    pub async fn new(
        selected: OptimPatternOrder,
        count: usize,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<Self> {
        match selected {
            OptimPatternOrder::Consecutive | OptimPatternOrder::Success => {
                return Ok(Self::Consecutive)
            }
            OptimPatternOrder::Random if count < 2 => return Ok(Self::Consecutive),
            OptimPatternOrder::Random => {}
        }
        // This is an index permutation, never a dense direction matrix.
        // Finish fallible storage admission before consuming stream words.
        let mut indices = buffer(count)?;
        for index in 0..count {
            indices.push(index);
            cooperation.completed(1).await?;
        }
        let runtime = cooperation.runtime().cloned();
        let mut turn = random::acquire_original_turn(runtime.as_ref(), "patternsearch").await?;
        super::super::random::shuffle_in_turn(&mut turn, &mut indices, cooperation).await?;
        // No arbitrary objective, nonlcon, observer or worker call owns a turn.
        drop(turn);
        Ok(Self::Random(indices))
    }
    pub fn at(&self, index: usize) -> usize {
        match self {
            Self::Consecutive => index,
            Self::Random(indices) => indices[index],
        }
    }
}

#[cfg(test)]
mod tests;
