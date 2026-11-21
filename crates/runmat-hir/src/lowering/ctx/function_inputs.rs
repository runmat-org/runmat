use crate::{BindingId, FunctionId, HirError, Span};
use runmat_parser::{
    Expr, FunctionArgumentsBlockKind, FunctionInputDeclaration, FunctionInputDeclarations, Stmt,
};
use runmat_types::{
    required_fixed_input_minimum, FunctionInputLayout, FunctionInputTarget, OrderedFunctionInputs,
};
use std::collections::HashSet;

/// Source-lowered input layout. Published HIR still uses only Legacy.
pub(super) enum LoweredFunctionInputs {
    Legacy {
        params: Vec<BindingId>,
        varargin: Option<BindingId>,
    },
    Ordered {
        layout: FunctionInputLayout<BindingId>,
        first_ignored: Span,
    },
}

pub(super) struct LoweredInputAbi {
    pub(super) bindings: Vec<BindingId>,
    pub(super) varargin: Option<BindingId>,
    pub(super) ordered: Option<OrderedFunctionInputs>,
}

impl LoweredFunctionInputs {
    pub(super) fn resolve(
        function: FunctionId,
        inputs: &FunctionInputDeclarations,
        mut bind: impl FnMut(&str) -> BindingId,
    ) -> Result<Self, HirError> {
        let first_ignored = inputs.validate_ignored_positions().map_err(|error| {
            let end = error
                .position
                .saturating_add(error.found_token.as_ref().map_or(0, String::len));
            HirError::new(error.message).with_span(Span {
                start: error.position,
                end,
            })
        })?;
        let minimum_fixed = if first_ignored.is_some() {
            exact_ignored_minimum(inputs)?
        } else {
            // Preserve named-only minimum semantics until they have their
            // own explicit admission and versioning decision.
            0
        };
        let mut fixed = Vec::with_capacity(inputs.signature.len());
        let mut varargin = None;
        for (index, input) in inputs.signature.iter().enumerate() {
            match input {
                FunctionInputDeclaration::Named { name, .. } => {
                    let binding = bind(name);
                    if index + 1 == inputs.signature.len() && name == "varargin" {
                        varargin = Some(binding);
                    } else {
                        fixed.push(FunctionInputTarget::Bind(binding));
                    }
                }
                FunctionInputDeclaration::Ignored(_) => fixed.push(FunctionInputTarget::Ignore),
            }
        }
        if let Some(first_ignored) = first_ignored {
            let layout = FunctionInputLayout::checked(function, fixed, minimum_fixed, varargin)
                .map_err(|error| HirError::new(error.to_string()).with_span(first_ignored))?;
            return Ok(Self::Ordered {
                layout,
                first_ignored,
            });
        }
        // Keep existing named-only declaration lists exactly as authored.
        // In legacy products the list includes the separately identified
        // varargin binding, and named-only minimum semantics stay unchanged.
        let params = fixed
            .into_iter()
            .map(|target| match target {
                FunctionInputTarget::Bind(binding) => Ok(binding),
                FunctionInputTarget::Ignore => Err(HirError::new(
                    "legacy function input layout contains an ignored input",
                )),
            })
            .chain(varargin.map(Ok))
            .collect::<Result<_, _>>()?;
        Ok(Self::Legacy { params, varargin })
    }

    pub(super) fn into_abi(self, stage_ordered_inputs: bool) -> Result<LoweredInputAbi, HirError> {
        match self {
            Self::Legacy { params, varargin } => Ok(LoweredInputAbi {
                bindings: params,
                varargin,
                ordered: None,
            }),
            Self::Ordered { layout, .. } if stage_ordered_inputs => Ok(LoweredInputAbi {
                bindings: layout
                    .bound_positions()
                    .map(|(_, binding)| binding)
                    .chain(layout.varargin())
                    .collect(),
                varargin: layout.varargin(),
                ordered: OrderedFunctionInputs::from_layout(&layout),
            }),
            Self::Ordered {
                layout,
                first_ignored,
            } => Err(HirError::new(format!(
                "{} ordered input positions require ordered executable input support",
                layout.fixed().len(),
            ))
            .with_identifier("RunMat:FunctionInputLayoutUnsupported")
            .with_span(first_ignored)),
        }
    }
}

fn exact_ignored_minimum(inputs: &FunctionInputDeclarations) -> Result<usize, HirError> {
    let mut named_inputs = HashSet::new();
    for (index, input) in inputs.signature.iter().enumerate() {
        if let Some(name) = input.name() {
            if !named_inputs.insert(name)
                || (name == "varargin" && index + 1 != inputs.signature.len())
            {
                return Err(HirError::new(
                    "function input names must be unique and varargin must be last",
                )
                .with_span(input.span()));
            }
        }
    }
    // Repeating/output/name-value blocks still use the existing lowerer's
    // unsupported path; do not infer a minimum for them.
    if inputs
        .argument_blocks
        .iter()
        .any(|block| block.kind != FunctionArgumentsBlockKind::Input)
    {
        return Err(HirError::new("unsupported function arguments-block kind")
            .with_identifier(super::IDENT_FUNCTION_ARGUMENT_VALIDATION_UNSUPPORTED));
    }
    let declarations = || {
        inputs
            .argument_blocks
            .iter()
            .flat_map(|block| &block.declarations)
    };
    if let Some(variadic) =
        declarations().find(|declaration| declaration.name() == Some("varargin"))
    {
        return Err(HirError::new(
            "an input arguments block cannot validate varargin as a fixed input",
        )
        .with_identifier(super::IDENT_FUNCTION_ARGUMENT_VALIDATION_UNSUPPORTED)
        .with_span(variadic.span()));
    }
    required_fixed_input_minimum(
        declarations()
            .enumerate()
            .filter_map(|(ordinal, declaration)| {
                declaration
                    .validation()
                    .map(|validation| (ordinal, validation.default_value.is_some()))
            }),
    )
    .map_err(|(ordinal, error)| {
        HirError::new(error.to_string())
            .with_identifier(super::IDENT_FUNCTION_ARGUMENT_VALIDATION_UNSUPPORTED)
            .with_span(inputs.signature[ordinal].span())
    })
}

pub(super) fn abstract_method_signature(
    statement: &Stmt,
) -> Option<(String, FunctionInputDeclarations, Vec<String>, Span)> {
    let (name, args, outputs, span) = match statement {
        Stmt::Assign(output, Expr::FuncCall(name, args, _), _, span) => {
            (name, args, vec![output.clone()], *span)
        }
        Stmt::ExprStmt(Expr::FuncCall(name, args, _), _, span) => (name, args, Vec::new(), *span),
        _ => return None,
    };
    let signature = args
        .iter()
        .map(|arg| match arg {
            Expr::Ident(name, span) => Some(FunctionInputDeclaration::Named {
                name: name.clone(),
                span: *span,
            }),
            _ => None,
        })
        .collect::<Option<_>>()?;
    Some((
        name.clone(),
        FunctionInputDeclarations {
            signature,
            argument_blocks: Vec::new(),
        },
        outputs,
        span,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_parser::FunctionArgumentDeclaration;

    #[test]
    fn ignored_positions_project_in_order_without_binding_or_publishing_legacy_hir() {
        let mut ast = runmat_parser::parse(
            "function y = f(first, x, third, last)\narguments\nfirst\nx\nthird\nlast = 1\nend\ny = x;\nend",
        )
        .unwrap();
        let Stmt::Function { inputs, .. } = &mut ast.body[0] else {
            panic!("function declaration");
        };
        let first_ignored = inputs.signature[0].span();
        for index in [0, 2] {
            inputs.signature[index] =
                FunctionInputDeclaration::Ignored(inputs.signature[index].span());
            let declaration = &mut inputs.argument_blocks[0].declarations[index];
            *declaration = FunctionArgumentDeclaration::Ignored(declaration.span());
        }
        let mut names = Vec::new();
        let mut bind = |name: &str| {
            let id = BindingId(names.len());
            names.push(name.to_owned());
            id
        };
        let function = FunctionId(3);
        let LoweredFunctionInputs::Ordered {
            layout: resolved, ..
        } = LoweredFunctionInputs::resolve(function, inputs, &mut bind).unwrap()
        else {
            panic!("ordered input layout")
        };
        assert_eq!(
            resolved.fixed(),
            &[
                FunctionInputTarget::Ignore,
                FunctionInputTarget::Bind(BindingId(0)),
                FunctionInputTarget::Ignore,
                FunctionInputTarget::Bind(BindingId(1)),
            ]
        );
        assert_eq!(resolved.function(), function);
        assert_eq!(resolved.minimum_fixed(), 2);
        assert_eq!(resolved.varargin(), None);
        assert_eq!(names, ["x", "last"]);

        // No arguments block: the original position count survives, while
        // varargin does not become an extra fixed slot.
        let mut ordinary = inputs.clone();
        ordinary.argument_blocks.clear();
        ordinary.signature.push(FunctionInputDeclaration::Named {
            name: "varargin".into(),
            span: Span::default(),
        });
        let mut next = 4;
        let LoweredFunctionInputs::Ordered {
            layout: resolved, ..
        } = LoweredFunctionInputs::resolve(function, &ordinary, |_| {
            let binding = BindingId(next);
            next += 1;
            binding
        })
        .unwrap()
        else {
            panic!("ordered input layout")
        };
        assert_eq!(resolved.fixed().len(), 4);
        assert_eq!(resolved.minimum_fixed(), 0);
        assert_eq!(resolved.varargin(), Some(BindingId(6)));

        let error = crate::lower(&ast, &crate::LoweringContext::empty()).unwrap_err();
        assert_eq!(
            error.identifier.as_deref(),
            Some("RunMat:FunctionInputLayoutUnsupported")
        );
        assert_eq!(error.span, Some(first_ignored));

        let (assembly, _) =
            super::super::LoweringCtx::lower_program(&ast, &crate::LoweringContext::empty(), true)
                .unwrap();
        let function = assembly.functions.iter().find(|f| f.name.0 == "f").unwrap();
        let layout = function
            .abi
            .ordered_input_layout(function.id)
            .unwrap()
            .unwrap();
        assert_eq!(layout.minimum_fixed(), 2);
        let [x, last] = function.abi.fixed_inputs[..] else {
            panic!("only real input bindings belong to the lexical ABI")
        };
        assert_eq!(
            layout.fixed(),
            &[
                FunctionInputTarget::Ignore,
                FunctionInputTarget::Bind(x),
                FunctionInputTarget::Ignore,
                FunctionInputTarget::Bind(last),
            ]
        );
        assert_eq!(
            function
                .argument_validations
                .iter()
                .map(|v| v.binding)
                .collect::<Vec<_>>(),
            [x, last]
        );
    }
}
