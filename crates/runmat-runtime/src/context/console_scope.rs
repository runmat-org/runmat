//! Console-only capture without a strong edge back to foreign adapters.
use super::RuntimeContext;
use crate::{console::ConsoleStream, RuntimeError};

pub(crate) struct RuntimeConsoleScope {
    context: RuntimeContext,
}

impl RuntimeConsoleScope {
    pub(super) fn new(context: RuntimeContext) -> Self {
        Self { context }
    }

    pub(crate) fn record(&self, stream: ConsoleStream, text: &str) -> Result<(), RuntimeError> {
        self.context.record_process_console(stream, text)
    }
}

#[cfg(test)]
mod tests;
