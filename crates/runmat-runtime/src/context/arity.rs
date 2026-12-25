/// The arity of one selected language invocation, not a session-wide stack.
///
/// Scripts have no function-call arity. VM intrinsics historically report
/// zero for them, while the two-argument arity-check builtins require a
/// function invocation and report their existing context-unavailable error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeInvocationArity {
    Script,
    Function {
        supplied_inputs: usize,
        requested_outputs: usize,
    },
}

impl RuntimeInvocationArity {
    pub const fn function(supplied_inputs: usize, requested_outputs: usize) -> Self {
        Self::Function {
            supplied_inputs,
            requested_outputs,
        }
    }

    pub const fn function_counts(self) -> Option<(usize, usize)> {
        match self {
            Self::Script => None,
            Self::Function {
                supplied_inputs,
                requested_outputs,
            } => Some((supplied_inputs, requested_outputs)),
        }
    }

    pub const fn intrinsic_counts(self) -> (usize, usize) {
        match self.function_counts() {
            Some(counts) => counts,
            None => (0, 0),
        }
    }
}

#[cfg(test)]
mod tests;
