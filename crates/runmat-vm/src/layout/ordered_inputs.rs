use super::{VmFunctionLayout, VmSlotId};
use crate::bytecode::program::FunctionArgumentValidation;
use crate::FunctionBytecode;
use runmat_mir::{MirFunctionInputLayout, MirLocalId};
use runmat_types::{FunctionInputLayout, FunctionInputTarget};
use runmat_value::FunctionDefinitionOwner;
use std::sync::{Arc, Weak};

/// Prepared in-memory VM projection of one checked MIR input declaration.
/// Legacy bytecode and frame codecs never encode or hydrate this metadata.
#[derive(Debug)]
pub struct VmOrderedFunctionInputs {
    definition: Weak<FunctionDefinitionOwner>,
    origin: Option<runmat_execution::FunctionBindingOrigin>,
    portable_function: runmat_types::ProgramFunctionId,
    bytecode_frame_count: usize,
    targets: FunctionInputLayout<VmSlotId>,
    validations: Vec<(usize, FunctionArgumentValidation)>,
}

impl VmOrderedFunctionInputs {
    pub fn targets(&self) -> &FunctionInputLayout<VmSlotId> {
        &self.targets
    }

    pub(crate) fn argument_validations(
        &self,
    ) -> impl Iterator<Item = (usize, &FunctionArgumentValidation)> {
        self.validations
            .iter()
            .map(|(index, validation)| (*index, validation))
    }

    pub(crate) fn verify_entry(&self, function: &FunctionBytecode) -> Result<(), &'static str> {
        if function.function != self.targets.function()
            || !self
                .definition
                .ptr_eq(&Arc::downgrade(&function.definition_owner))
            || function.binding_origin != self.origin
            || function.portable_function != self.portable_function
            || function.var_count != self.bytecode_frame_count
        {
            return Err("ordered inputs belong to a different bytecode definition");
        }
        if !self
            .targets
            .bound_positions()
            .map(|(_, slot)| slot.0)
            .eq(function.input_slots.iter().copied())
            || self.targets.varargin().map(|slot| slot.0) != function.varargin_slot
        {
            return Err("ordered VM entry differs from its declared input slots");
        }
        if self
            .targets
            .bound_positions()
            .map(|(_, slot)| slot)
            .chain(self.targets.varargin())
            .any(|slot| function.capture_slots.contains(&slot.0))
        {
            return Err("ordered VM input aliases a capture slot");
        }
        Ok(())
    }

    /// Reissue only from the still-valid original definition. A remap changes
    /// the local function coordinate or owner, not its frame slots or origin.
    pub(crate) fn reissue(
        &self,
        original: &FunctionBytecode,
        function: runmat_hir::FunctionId,
        definition: &Arc<FunctionDefinitionOwner>,
    ) -> Result<Self, &'static str> {
        self.verify_entry(original)?;
        let targets = FunctionInputLayout::checked(
            function,
            self.targets.fixed().to_vec(),
            self.targets.minimum_fixed(),
            self.targets.varargin(),
        )
        .map_err(|_| "invalid ordered inputs after definition remap")?;
        Ok(Self {
            definition: Arc::downgrade(definition),
            origin: self.origin,
            portable_function: self.portable_function,
            bytecode_frame_count: self.bytecode_frame_count,
            targets,
            validations: self.validations.clone(),
        })
    }

    pub(crate) fn at_compiler_origin(
        &self,
        original: &FunctionBytecode,
        origin: runmat_execution::FunctionBindingOrigin,
    ) -> Result<Self, &'static str> {
        let mut issued = self.reissue(original, original.function, &original.definition_owner)?;
        issued.origin = Some(origin);
        Ok(issued)
    }
}

impl VmFunctionLayout {
    fn project_ordered_targets(
        &self,
        mir: &MirFunctionInputLayout<'_>,
    ) -> Result<FunctionInputLayout<VmSlotId>, String> {
        if self.function != mir.body().function
            || self.source_role != mir.metadata().source_role
            || self.display_name != mir.metadata().name.0
        {
            return Err("VM input layout differs from its exact MIR body".into());
        }
        let resolve = |local: MirLocalId| {
            let binding = mir
                .body()
                .locals
                .get(local.0)
                .filter(|entry| entry.id == local)
                .and_then(|entry| entry.binding)
                .ok_or("ordered MIR input has no exact local binding")?;
            let slot = self
                .mir_local_slots
                .get(&local)
                .copied()
                .filter(|slot| {
                    self.binding_slots.get(&binding) == Some(slot) && slot.0 < self.local_count
                })
                .ok_or("ordered MIR input differs from its exact VM binding slot")?;
            Ok::<_, &str>(slot)
        };
        let fixed = mir
            .targets()
            .fixed()
            .iter()
            .map(|target| match *target {
                FunctionInputTarget::Bind(local) => resolve(local).map(FunctionInputTarget::Bind),
                FunctionInputTarget::Ignore => Ok(FunctionInputTarget::Ignore),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let varargin = mir.targets().varargin().map(resolve).transpose()?;
        let targets = FunctionInputLayout::checked(
            self.function,
            fixed,
            mir.targets().minimum_fixed(),
            varargin,
        )
        .map_err(|error| error.to_string())?;
        if self.frame_abi.varargin != varargin
            || !targets
                .bound_positions()
                .map(|(_, slot)| slot)
                .chain(varargin)
                .eq(self.frame_abi.fixed_inputs.iter().copied())
        {
            return Err("ordered inputs differ from the VM lexical parameter slots".into());
        }
        if targets
            .bound_positions()
            .map(|(_, slot)| slot)
            .chain(varargin)
            .any(|slot| self.captures.iter().any(|capture| capture.slot == slot))
        {
            return Err("ordered VM layout aliases a capture slot".into());
        }
        Ok(targets)
    }

    /// Check the declared VM layout even when this product did not select
    /// the function's executable body.
    pub(crate) fn validate_ordered_input_layout(
        &self,
        mir: &MirFunctionInputLayout<'_>,
    ) -> Result<(), String> {
        self.project_ordered_targets(mir).map(|_| ())
    }

    /// Check the compiler's binding and local maps before producing VM
    /// positions. This does not enroll the definition for ordered execution.
    pub(crate) fn project_ordered_function_inputs(
        &self,
        mir: &MirFunctionInputLayout<'_>,
        function: &FunctionBytecode,
    ) -> Result<VmOrderedFunctionInputs, String> {
        if self.function != function.function
            // Emission may append private scratch slots after the semantic
            // layout. Inputs still have to map inside that original layout.
            || self.local_count > function.var_count
            || self.source_role != function.source_role
        {
            return Err("VM input projection differs from its selected bytecode body".into());
        }
        let targets = self.project_ordered_targets(mir)?;
        let validations = mir
            .validations()
            .iter()
            .enumerate()
            .filter_map(|(index, validation)| validation.map(|validation| (index, validation)))
            .map(|(index, validation)| {
                let FunctionInputTarget::Bind(slot) = targets.fixed()[index] else {
                    return Err("an ignored VM input cannot have a validator");
                };
                Ok((
                    index,
                    FunctionArgumentValidation::from_mir(slot.0, validation),
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Semantic literals have a lossless codec, including signed zero
        // and NaN payloads. Comparing floats via PartialEq drops that identity.
        let encoded = |validation: &FunctionArgumentValidation| {
            serde_json::to_vec(validation).map_err(|error| error.to_string())
        };
        if validations.len() != function.argument_validations.len() {
            return Err("ordered VM validation inventory differs from MIR".into());
        }
        for ((_, expected), actual) in validations.iter().zip(&function.argument_validations) {
            if encoded(expected)? != encoded(actual)? {
                return Err(
                    "ordered VM input validation differs from its selected MIR declaration".into(),
                );
            }
        }
        let prepared = VmOrderedFunctionInputs {
            definition: Arc::downgrade(&function.definition_owner),
            origin: function.binding_origin,
            portable_function: function.portable_function,
            bytecode_frame_count: function.var_count,
            targets,
            validations,
        };
        prepared.verify_entry(function)?;
        Ok(prepared)
    }
}
