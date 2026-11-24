use crate::{MirAssembly, MirBody, MirFunctionMetadata, MirLocalId, MirLocalKind};
use runmat_types::{
    required_fixed_input_minimum, BindingId, FunctionArgumentValidation, FunctionId,
    FunctionInputLayout, FunctionInputTarget, FunctionKind,
};
use std::collections::HashMap;

/// A checked projection against one MIR body and its function metadata.
/// It carries original caller positions and has no retained wire format.
#[derive(Debug)]
pub struct MirFunctionInputLayout<'a> {
    body: &'a MirBody,
    metadata: &'a MirFunctionMetadata,
    targets: FunctionInputLayout<MirLocalId>,
    validations: Vec<Option<&'a FunctionArgumentValidation>>,
}

impl<'a> MirFunctionInputLayout<'a> {
    pub fn body(&self) -> &'a MirBody {
        self.body
    }

    pub fn metadata(&self) -> &'a MirFunctionMetadata {
        self.metadata
    }

    pub fn targets(&self) -> &FunctionInputLayout<MirLocalId> {
        &self.targets
    }

    /// The slice covers every fixed position, including ignored slots and
    /// positions without a declared validator. Index it by caller ordinal.
    pub fn validations(&self) -> &[Option<&'a FunctionArgumentValidation>] {
        &self.validations
    }
}

impl MirAssembly {
    /// Current executable component revisions must refuse positional
    /// declarations rather than interpret their compact names as positions.
    pub fn verify_legacy_function_inputs(&self) -> Result<(), String> {
        if let Some((function, _)) = self
            .bodies
            .iter()
            .find(|(_, body)| body.abi.ordered_inputs.is_some())
        {
            return Err(format!(
                "MIR function {function:?} requires ordered executable input support"
            ));
        }
        Ok(())
    }

    /// Read the only retained ordered input authority for this body. A
    /// versioned reader must select the exact body and metadata together.
    pub fn retained_ordered_function_inputs(
        &self,
        function: FunctionId,
    ) -> Result<Option<MirFunctionInputLayout<'_>>, String> {
        let body = self.ordered_body(function)?;
        body.abi
            .ordered_input_layout(function)?
            .map(|bindings| self.project_checked_ordered_bindings(body, &bindings))
            .transpose()
    }

    /// Check every ordered declaration before an enclosing product can use
    /// them. Functions without that metadata keep their legacy input rules.
    pub fn verify_retained_ordered_function_inputs(&self) -> Result<(), String> {
        for (&function, body) in &self.bodies {
            if body.abi.ordered_inputs.is_some() {
                self.retained_ordered_function_inputs(function)?;
            }
        }
        Ok(())
    }

    /// Project a new ordered contract onto existing lexical parameter locals.
    /// This prepares metadata for a versioned executor, not a retained
    /// MIR-18 encoding or admission to either current executor.
    pub fn project_ordered_function_inputs(
        &self,
        bindings: &FunctionInputLayout<BindingId>,
    ) -> Result<MirFunctionInputLayout<'_>, String> {
        let function = bindings.function();
        let body = self.ordered_body(function)?;
        if body
            .abi
            .ordered_input_layout(function)?
            .is_some_and(|retained| &retained != bindings)
        {
            return Err("ordered inputs differ from the MIR body's retained declaration".into());
        }
        self.project_checked_ordered_bindings(body, bindings)
    }

    fn ordered_body(&self, function: FunctionId) -> Result<&MirBody, String> {
        self.bodies
            .get(&function)
            .filter(|body| body.function == function)
            .ok_or_else(|| "ordered inputs do not have a matching MIR body owner".into())
    }

    fn project_checked_ordered_bindings<'a>(
        &'a self,
        body: &'a MirBody,
        bindings: &FunctionInputLayout<BindingId>,
    ) -> Result<MirFunctionInputLayout<'a>, String> {
        let function = body.function;
        let metadata = self
            .functions
            .get(&function)
            .ok_or("ordered inputs do not have matching MIR function metadata")?;
        if bindings.fixed().contains(&FunctionInputTarget::Ignore)
            && !matches!(
                metadata.kind,
                FunctionKind::Named | FunctionKind::ClassMethod { .. }
            )
        {
            return Err("ignored inputs require a named function or method declaration".into());
        }
        let locals = parameter_locals(body, bindings)?;
        let resolve = |binding| {
            locals
                .get(&binding)
                .and_then(|local| *local)
                .ok_or("ordered input binding has no exact MIR parameter local")
        };
        let fixed = bindings
            .fixed()
            .iter()
            .map(|target| match *target {
                FunctionInputTarget::Bind(binding) => {
                    resolve(binding).map(FunctionInputTarget::Bind)
                }
                FunctionInputTarget::Ignore => Ok(FunctionInputTarget::Ignore),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let targets = FunctionInputLayout::checked(
            function,
            fixed,
            bindings.minimum_fixed(),
            bindings.varargin().map(resolve).transpose()?,
        )
        .map_err(|error| error.to_string())?;
        let validations = project_validations(metadata, bindings)?;
        Ok(MirFunctionInputLayout {
            body,
            metadata,
            targets,
            validations,
        })
    }
}

fn parameter_locals(
    body: &MirBody,
    bindings: &FunctionInputLayout<BindingId>,
) -> Result<HashMap<BindingId, Option<MirLocalId>>, String> {
    let declared = || {
        bindings
            .bound_positions()
            .map(|(_, binding)| binding)
            .chain(bindings.varargin())
    };
    // This is the unchanged lexical declaration inventory, including
    // its historical trailing varargin. It is not a position count.
    if !declared().eq(body.abi.fixed_inputs.iter().copied())
        || body.abi.varargin != bindings.varargin()
    {
        return Err("ordered bindings differ from the exact MIR lexical input declarations".into());
    }
    let mut locals = declared()
        .map(|binding| (binding, None))
        .collect::<HashMap<_, _>>();
    for (index, local) in body.locals.iter().enumerate() {
        if local.id != MirLocalId(index) {
            return Err("MIR local identity differs from its body slot".into());
        }
        let selected = local.binding.and_then(|binding| locals.get_mut(&binding));
        match (selected, &local.kind) {
            (Some(entry), MirLocalKind::Parameter) => {
                if entry.replace(local.id).is_some() {
                    return Err("ordered input has multiple MIR parameter locals".into());
                }
            }
            (Some(_), _) => return Err("ordered input is not a MIR parameter local".into()),
            (None, MirLocalKind::Parameter) => {
                return Err("MIR parameter local is absent from the ordered declarations".into())
            }
            (None, _) => {}
        }
    }
    if locals.values().any(Option::is_none) {
        return Err("ordered input binding has no exact MIR parameter local".into());
    }
    Ok(locals)
}

fn project_validations<'a>(
    metadata: &'a MirFunctionMetadata,
    bindings: &FunctionInputLayout<BindingId>,
) -> Result<Vec<Option<&'a FunctionArgumentValidation>>, String> {
    let mut validations = vec![None; bindings.fixed().len()];
    if !metadata.argument_validations.is_empty() {
        let mut positions = bindings.bound_positions();
        for validation in &metadata.argument_validations {
            let (ordinal, _) = positions
                .next()
                .filter(|(_, binding)| *binding == validation.binding)
                .ok_or("MIR argument validation differs from the next ordered binding")?;
            validations[ordinal] = Some(validation);
        }
        if positions.next().is_some() {
            return Err("MIR argument validations omit an ordered binding".into());
        }
    }
    let minimum = required_fixed_input_minimum(validations.iter().enumerate().filter_map(
        |(ordinal, validation)| {
            validation.map(|validation| (ordinal, validation.default_value.is_some()))
        },
    ))
    .map_err(|(ordinal, error)| format!("MIR input {ordinal}: {error}"))?;
    if minimum != bindings.minimum_fixed() {
        return Err("ordered input minimum differs from its MIR argument validations".into());
    }
    Ok(validations)
}
