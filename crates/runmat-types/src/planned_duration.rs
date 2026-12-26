//! The planned duration of a task, and whether it is a limit.
//!
//! Every task plan states a duration. Studies store that number, and resource plans, reservations
//! and saved results are compared by it, so it is always present. When nobody chose a duration the
//! plan carries [`STANDING_WALL_MILLIS`], which reserves an hour and stops nothing. Every other
//! value was chosen by somebody and is a limit.
//!
//! A host that grants a task a fixed time, such as a cluster allocation, states it as the task's
//! deadline. A granted hour equals the standing duration, so the duration alone cannot carry it.

/// The planned duration of a task for which nobody chose a limit.
///
/// It is part of stored study definitions and resource plans. Changing it changes their checksums.
pub const STANDING_WALL_MILLIS: u64 = 3_600_000;

/// The limit that a planned duration places on a task, or `None` when it places none.
pub const fn wall_limit_millis(planned_millis: u64) -> Option<u64> {
    if planned_millis == STANDING_WALL_MILLIS {
        None
    } else {
        Some(planned_millis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_standing_duration_places_no_limit() {
        // Stored studies contain this exact number.
        assert_eq!(STANDING_WALL_MILLIS, 3_600_000);
        assert_eq!(wall_limit_millis(STANDING_WALL_MILLIS), None);
        for chosen in [1, 3_599_999, 3_600_001, 86_400_000] {
            assert_eq!(wall_limit_millis(chosen), Some(chosen));
        }
    }
}
