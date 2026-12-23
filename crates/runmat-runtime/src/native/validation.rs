use super::{
    NativeCall, NativeCancellationReason, NativeDeoptReason, NativeExit, NativeExitKind,
    NativeFrame, NativeResumeKind, NativeRootSet, NativeSafepoint, NativeSourceMapView,
    NATIVE_ABI_VERSION,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeAbiError {
    pub field: &'static str,
    pub message: &'static str,
}

impl NativeAbiError {
    pub(super) const fn new(field: &'static str, message: &'static str) -> Self {
        Self { field, message }
    }
}

impl std::fmt::Display for NativeAbiError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "invalid {}: {}", self.field, self.message)
    }
}

impl std::error::Error for NativeAbiError {}

impl NativeRootSet {
    pub fn validate(self) -> Result<(), NativeAbiError> {
        validate_slice("native.roots", self.roots, self.count)
    }
}

impl NativeSourceMapView {
    pub fn validate(self) -> Result<(), NativeAbiError> {
        validate_slice("native.source_map", self.entries, self.count)
    }
}

impl NativeFrame {
    pub fn validate(&self) -> Result<(), NativeAbiError> {
        validate_version(self.abi_version)?;
        if !self.kind.is_known() {
            return Err(NativeAbiError::new(
                "native.frame.kind",
                "frame kind is unknown",
            ));
        }
        validate_zero("native.frame.flags", self.flags)?;
        validate_zero("native.frame.reserved", self.reserved)?;
        validate_slice("native.frame.locals", self.locals, self.local_count)?;
        validate_slice(
            "native.frame.operands",
            self.operands,
            self.operand_capacity,
        )?;
        self.roots.validate()?;
        if self.resume.is_null() {
            return Err(NativeAbiError::new(
                "native.frame.resume",
                "exact resume state is required",
            ));
        }
        Ok(())
    }
}

impl NativeCall {
    pub fn validate(&self) -> Result<(), NativeAbiError> {
        validate_version(self.abi_version)?;
        if !self.kind.is_known() {
            return Err(NativeAbiError::new(
                "native.call.kind",
                "call kind is unknown",
            ));
        }
        validate_zero("native.call.flags", self.flags)?;
        if self.host.is_null() {
            return Err(NativeAbiError::new(
                "native.call.host",
                "host service table must not be null",
            ));
        }
        if self.frame.is_null() {
            return Err(NativeAbiError::new(
                "native.call.frame",
                "frame must not be null",
            ));
        }
        validate_slice("native.call.arguments", self.arguments, self.argument_count)?;
        validate_slice("native.call.results", self.results, self.result_capacity)?;
        if self.requested_outputs as usize > self.result_capacity {
            return Err(NativeAbiError::new(
                "native.call.requested_outputs",
                "requested outputs exceed result capacity",
            ));
        }
        Ok(())
    }
}

impl NativeExit {
    pub fn validate(&self) -> Result<(), NativeAbiError> {
        validate_version(self.abi_version)?;
        validate_zero("native.exit.flags", self.flags)?;
        match self.kind {
            NativeExitKind::COMPLETED => Ok(()),
            NativeExitKind::EXCEPTION
                if self.exception.handle != 0 && self.exception.generation != 0 =>
            {
                self.exception.source.validate()
            }
            NativeExitKind::CANCELLED
                if self.cancellation.reason.is_known()
                    && self.cancellation.reserved == 0
                    && self.cancellation.generation != 0 =>
            {
                Ok(())
            }
            NativeExitKind::SUSPENDED => {
                if self.suspension.continuation == 0
                    || self.suspension.generation == 0
                    || self.suspension.resume.is_null()
                {
                    return Err(NativeAbiError::new(
                        "native.exit.suspension",
                        "continuation and exact resume state are required",
                    ));
                }
                self.suspension.roots.validate()
            }
            NativeExitKind::DEOPTIMIZED
                if self.deoptimization.reason.is_known()
                    && self.deoptimization.target.is_known()
                    && !self.deoptimization.resume.is_null() =>
            {
                Ok(())
            }
            NativeExitKind::EXCEPTION => Err(NativeAbiError::new(
                "native.exit.exception",
                "exception handle, generation, and source must be valid",
            )),
            NativeExitKind::CANCELLED => Err(NativeAbiError::new(
                "native.exit.cancellation",
                "cancellation reason, generation, and reserved fields must be valid",
            )),
            NativeExitKind::DEOPTIMIZED => Err(NativeAbiError::new(
                "native.exit.deoptimization",
                "reason, target, and resume state must be valid",
            )),
            _ => Err(NativeAbiError::new(
                "native.exit.kind",
                "exit kind is unknown",
            )),
        }
    }
}

impl NativeSafepoint {
    pub fn validate(&self) -> Result<(), NativeAbiError> {
        if self.resume.is_null() {
            return Err(NativeAbiError::new(
                "native.safepoint.resume",
                "exact resume state is required",
            ));
        }
        self.roots.validate()
    }
}

impl super::NativeResumeState {
    pub fn validate(&self) -> Result<(), NativeAbiError> {
        validate_zero("native.resume.flags", self.flags)?;
        validate_zero("native.resume.reserved", self.reserved)?;
        if !super::NativeSitePhase(self.phase).is_known() {
            return Err(NativeAbiError::new(
                "native.resume.phase",
                "resume site phase is unknown",
            ));
        }
        self.source.validate()
    }
}

impl NativeCancellationReason {
    pub const fn is_known(self) -> bool {
        self.0 <= Self::SHUTDOWN.0
    }
}

impl NativeResumeKind {
    pub const fn is_known(self) -> bool {
        self.0 <= Self::OPTIMIZED_NATIVE.0
    }
}

impl NativeDeoptReason {
    pub const fn is_known(self) -> bool {
        self.0 <= Self::EXPLICIT_SLOW_PATH.0
    }
}

fn validate_version(version: u32) -> Result<(), NativeAbiError> {
    if version != NATIVE_ABI_VERSION.encoded() {
        return Err(NativeAbiError::new(
            "native.abi_version",
            "unsupported native ABI version",
        ));
    }
    Ok(())
}

fn validate_zero(field: &'static str, value: u32) -> Result<(), NativeAbiError> {
    if value != 0 {
        return Err(NativeAbiError::new(
            field,
            "reserved bits must be zero for this ABI revision",
        ));
    }
    Ok(())
}

pub(super) fn validate_slice<T>(
    field: &'static str,
    pointer: *const T,
    count: usize,
) -> Result<(), NativeAbiError> {
    if pointer.is_null() != (count == 0) {
        return Err(NativeAbiError::new(
            field,
            "pointer must be null exactly when count is zero",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
