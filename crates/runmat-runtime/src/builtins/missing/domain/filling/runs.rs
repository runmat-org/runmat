//! Missing-run geometry shared by nearest numeric and text filling.
//! The cursor observes each original boundary before any replacement occurs.

pub(super) struct MissingRuns {
    cursor: usize,
    length: usize,
}

pub(super) struct MissingRun {
    pub start: usize,
    pub end: usize,
    previous: Option<usize>,
    next: Option<usize>,
}

impl MissingRuns {
    pub fn new(length: usize) -> Self {
        Self { cursor: 0, length }
    }

    pub fn next(&mut self, mut is_missing: impl FnMut(usize) -> bool) -> Option<MissingRun> {
        while self.cursor < self.length && !is_missing(self.cursor) {
            self.cursor += 1;
        }
        if self.cursor == self.length {
            return None;
        }
        let start = self.cursor;
        while self.cursor < self.length && is_missing(self.cursor) {
            self.cursor += 1;
        }
        Some(MissingRun {
            start,
            end: self.cursor,
            previous: start.checked_sub(1),
            next: (self.cursor < self.length).then_some(self.cursor),
        })
    }
}

impl MissingRun {
    pub fn nearest_source(&self, position: usize) -> Option<usize> {
        debug_assert!(position >= self.start && position < self.end);
        match (self.previous, self.next) {
            (Some(previous), Some(next)) if next - position < position - previous => Some(next),
            (Some(previous), _) => Some(previous),
            (_, next) => next,
        }
    }
}

#[cfg(test)]
mod tests;
