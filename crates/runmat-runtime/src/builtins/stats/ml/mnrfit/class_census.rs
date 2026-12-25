//! Bounded cooperative ordering for observed response classes.

use std::cmp::Ordering;

use super::{invalid, BuiltinResult, FitCooperation};

mod text;
pub(super) use self::text::{clone_text, find_text_class, sort_unique_text};

const RUN: usize = 4_096;

/// Sort and deduplicate without an unbounded synchronous `sort` turn. Values
/// move between checked scratch vectors; each comparison keeps its caller's
/// exact class ordering and equality relation.
pub(super) async fn sort_unique<T: Default>(
    mut values: Vec<T>,
    compare: impl Fn(&T, &T) -> Ordering,
    equivalent: impl Fn(&T, &T) -> bool,
    role: &str,
    cooperation: &mut FitCooperation,
) -> BuiltinResult<Vec<T>> {
    for chunk in values.chunks_mut(RUN) {
        chunk.sort_by(&compare);
        cooperation.completed(chunk.len() as u64).await?;
    }
    let len = values.len();
    if len > RUN {
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(len)
            .map_err(|_| invalid(format!("mnrfit: {role} exceeds available host resources")))?;
        let mut width = RUN;
        while width < len {
            let mut start = 0;
            let mut completed = 0u64;
            while start < len {
                let middle = start.saturating_add(width).min(len);
                let end = middle.saturating_add(width).min(len);
                let (mut left, mut right) = (start, middle);
                while left < middle || right < end {
                    let take_left = right == end
                        || (left < middle
                            && compare(&values[left], &values[right]) != Ordering::Greater);
                    let selected = if take_left {
                        let selected = left;
                        left += 1;
                        selected
                    } else {
                        let selected = right;
                        right += 1;
                        selected
                    };
                    scratch.push(std::mem::take(&mut values[selected]));
                    completed += 1;
                    if completed == 16_384 {
                        cooperation.completed(completed).await?;
                        completed = 0;
                    }
                }
                start = end;
            }
            cooperation.completed(completed).await?;
            values.clear();
            std::mem::swap(&mut values, &mut scratch);
            width = width.saturating_mul(2);
        }
    }
    let mut unique = Vec::new();
    unique
        .try_reserve_exact(values.len())
        .map_err(|_| invalid(format!("mnrfit: {role} exceeds available host resources")))?;
    let mut completed = 0u64;
    for mut value in values {
        if unique.last().is_none_or(|last| !equivalent(last, &value)) {
            unique.push(std::mem::take(&mut value));
        }
        completed += 1;
        if completed == 16_384 {
            cooperation.completed(completed).await?;
            completed = 0;
        }
    }
    cooperation.completed(completed).await?;
    Ok(unique)
}

#[cfg(test)]
mod tests;
