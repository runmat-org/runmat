//! Checked, non-serialized input placement for an exact Native function.
use super::{NativeFunction, NativeLocalId, NativeLocalKind};
use crate::{NativeCodegenError, NativeCodegenResult};
use runmat_execution::Digest;
use runmat_mir::{MirFunctionInputLayout, MirLocalId};
use runmat_types::{FunctionInputLayout, FunctionInputTarget, ProgramFunctionId, ProgramSourceId};

/// Transient projection of a checked MIR layout. It has no Native IR wire
/// representation. Executable admission must use the retained declaration
/// in the exact canonical MIR body, not an out-of-band positional layout.
pub struct NativeOrderedFunctionInputs {
    targets: FunctionInputLayout<NativeLocalId>,
    body: Digest,
    portable: ProgramFunctionId,
    source: ProgramSourceId,
}

impl NativeOrderedFunctionInputs {
    /// Bind the ordered declaration in the exact canonical MIR. Check the
    /// body digest even for named-only functions: a partial or older MIR
    /// cannot reclassify an ordered native function as an ordinary one.
    pub fn project_retained(
        mir: &runmat_mir::MirAssembly,
        native: &NativeFunction,
    ) -> NativeCodegenResult<Option<Self>> {
        let error = |message: String| {
            NativeCodegenError::new("native.ir.ordered_inputs", message).at_function(native.id)
        };
        if let Some(layout) = mir
            .retained_ordered_function_inputs(native.id)
            .map_err(error)?
        {
            return Self::project(&layout, native).map(Some);
        }
        let body = mir
            .bodies
            .get(&native.id)
            .filter(|body| body.function == native.id)
            .ok_or_else(|| error("selected Native function has no canonical MIR body".into()))?;
        let metadata = mir.functions.get(&native.id).ok_or_else(|| {
            error("selected Native function has no canonical MIR metadata".into())
        })?;
        if native.source != metadata.source
            || native.mir_body_digest != crate::ir::mir_body_digest(metadata, body)?
        {
            return Err(error(
                "selected Native function does not match canonical MIR".into(),
            ));
        }
        Ok(None)
    }

    pub fn project(
        mir: &MirFunctionInputLayout<'_>,
        native: &NativeFunction,
    ) -> NativeCodegenResult<Self> {
        let error = |message| {
            NativeCodegenError::new("native.ir.ordered_inputs", message).at_function(native.id)
        };
        let body = mir.body();
        let metadata = mir.metadata();
        let digest = crate::ir::mir_body_digest(metadata, body)?;
        if body.function != native.id
            || digest != native.mir_body_digest
            || native.source != metadata.source
            || native.locals.len() != body.locals.len()
        {
            return Err(error(
                "ordered MIR inputs belong to a different Native body",
            ));
        }
        let local = |MirLocalId(index)| -> NativeCodegenResult<NativeLocalId> {
            let source = &body.locals[index];
            let native = &native.locals[index];
            let id = u32::try_from(index)
                .map(NativeLocalId)
                .map_err(|_| error("MIR parameter slot exceeds Native local identity"))?;
            if native.id != id
                || native.binding != source.binding
                || native.kind != NativeLocalKind::Parameter
            {
                return Err(error(
                    "Native parameter local differs from the checked MIR local",
                ));
            }
            Ok(id)
        };
        let fixed = mir
            .targets()
            .fixed()
            .iter()
            .map(|target| match *target {
                FunctionInputTarget::Bind(id) => local(id).map(FunctionInputTarget::Bind),
                FunctionInputTarget::Ignore => Ok(FunctionInputTarget::Ignore),
            })
            .collect::<NativeCodegenResult<Vec<_>>>()?;
        let targets = FunctionInputLayout::checked(
            native.id,
            fixed,
            mir.targets().minimum_fixed(),
            mir.targets().varargin().map(local).transpose()?,
        )
        .map_err(|failure| {
            NativeCodegenError::new("native.ir.ordered_inputs", failure.to_string())
                .at_function(native.id)
        })?;
        let ordered = Self {
            targets,
            body: digest,
            portable: native.portable_id,
            source: native.source,
        };
        if !ordered.matches_function(native) {
            return Err(error(
                "ordered layout differs from Native lexical input declarations",
            ));
        }
        let mut native_validations = native.argument_validations.iter();
        for (ordinal, validation) in mir.validations().iter().enumerate() {
            let Some(validation) = validation else {
                continue;
            };
            let FunctionInputTarget::Bind(id) = ordered.targets.fixed()[ordinal] else {
                return Err(error("ignored position cannot own validation"));
            };
            let mismatch =
                || error("Native argument validation differs from the checked MIR input");
            let actual = native_validations.next().ok_or_else(mismatch)?;
            if !actual
                .matches_canonical_declaration(
                    id,
                    validation.size.as_ref(),
                    validation.class_name.as_deref(),
                    &validation.validators,
                    validation.default_value.as_ref(),
                )
                .map_err(|failure| failure.at_function(native.id))?
            {
                return Err(mismatch());
            }
        }
        if native_validations.next().is_some() {
            return Err(error("unexpected Native input validation"));
        }
        Ok(ordered)
    }

    pub fn targets(&self) -> &FunctionInputLayout<NativeLocalId> {
        &self.targets
    }

    pub fn matches_function(&self, function: &NativeFunction) -> bool {
        self.targets.function() == function.id
            && self.body == function.mir_body_digest
            && self.portable == function.portable_id
            && self.source == function.source
            && self.targets.varargin() == function.abi.varargin
            && self.targets.bound_positions().map(|(_, id)| id).eq(function
                .abi
                .fixed_inputs
                .iter()
                .copied())
    }
}
