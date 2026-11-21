use crate::{BindingId, HirError, Span};
use runmat_parser::{
    Expr, FunctionArgumentsBlockKind, FunctionInputDeclaration, FunctionInputDeclarations, Stmt,
};
use runmat_types::FunctionInputTarget;
use std::collections::HashSet;

/// Source-lowered input layout. The retained HIR keeps its old wire shape
/// until every executor and artifact owner can admit this full layout.
pub(super) struct LoweredFunctionInputs {
    fixed: Vec<FunctionInputTarget<BindingId>>,
    minimum_fixed: usize,
    varargin: Option<BindingId>,
    first_ignored: Option<Span>,
}

impl LoweredFunctionInputs {
    pub(super) fn resolve(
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
        Ok(Self {
            fixed,
            minimum_fixed,
            varargin,
            first_ignored,
        })
    }

    pub(super) fn into_legacy(
        self,
        function_span: Span,
    ) -> Result<(Vec<BindingId>, Option<BindingId>), HirError> {
        let unsupported = || {
            HirError::new("ignored function inputs require the ordered executable input layout")
                .with_identifier("RunMat:FunctionInputLayoutUnsupported")
                .with_span(self.first_ignored.unwrap_or(function_span))
        };
        if self.minimum_fixed != 0 {
            return Err(unsupported());
        }
        let params = self.fixed.into_iter().map(|target| match target {
            FunctionInputTarget::Bind(binding) => Ok(binding),
            FunctionInputTarget::Ignore => Err(unsupported()),
        });
        // Existing executable consumers retain varargin in the declaration
        // vector as well as its independent ABI field.
        Ok((
            params
                .chain(self.varargin.map(Ok))
                .collect::<Result<_, _>>()?,
            self.varargin,
        ))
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
    let mut minimum = 0;
    let mut optional_named = false;
    for (index, declaration) in inputs
        .argument_blocks
        .iter()
        .flat_map(|block| &block.declarations)
        .enumerate()
    {
        let Some(validation) = declaration.validation() else {
            continue;
        };
        if validation.name == "varargin" {
            return Err(HirError::new(
                "an input arguments block cannot validate varargin as a fixed input",
            )
            .with_identifier(super::IDENT_FUNCTION_ARGUMENT_VALIDATION_UNSUPPORTED)
            .with_span(declaration.span()));
        }
        if validation.default_value.is_some() {
            optional_named = true;
        } else {
            if optional_named {
                return Err(HirError::new(
                    "a required input cannot follow an input with a default",
                )
                .with_identifier(super::IDENT_FUNCTION_ARGUMENT_VALIDATION_UNSUPPORTED)
                .with_span(declaration.span()));
            }
            minimum = index + 1;
        }
    }
    Ok(minimum)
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
        let resolved = LoweredFunctionInputs::resolve(inputs, &mut bind).unwrap();
        assert_eq!(
            resolved.fixed,
            [
                FunctionInputTarget::Ignore,
                FunctionInputTarget::Bind(BindingId(0)),
                FunctionInputTarget::Ignore,
                FunctionInputTarget::Bind(BindingId(1)),
            ]
        );
        assert_eq!(resolved.minimum_fixed, 2);
        assert_eq!(resolved.varargin, None);
        assert_eq!(names, ["x", "last"]);

        // No arguments block: the original position count survives, while
        // varargin does not become an extra fixed slot.
        let mut ordinary = inputs.clone();
        ordinary.argument_blocks.clear();
        ordinary.signature.push(FunctionInputDeclaration::Named {
            name: "varargin".into(),
            span: Span::default(),
        });
        let resolved = LoweredFunctionInputs::resolve(&ordinary, |_| BindingId(3)).unwrap();
        assert_eq!(resolved.fixed.len(), 4);
        assert_eq!(resolved.minimum_fixed, 0);
        assert_eq!(resolved.varargin, Some(BindingId(3)));

        let error = crate::lower(&ast, &crate::LoweringContext::empty()).unwrap_err();
        assert_eq!(
            error.identifier.as_deref(),
            Some("RunMat:FunctionInputLayoutUnsupported")
        );
        assert_eq!(error.span, Some(first_ignored));
    }
}
