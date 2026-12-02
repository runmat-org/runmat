//! External class static calls share resolution whether parentheses are present or omitted.
use super::*;

impl LoweringCtx {
    pub(super) fn lower_external_static_method(
        &mut self,
        base: &AstExpr,
        name: &str,
        args: &[AstExpr],
        requested_outputs: RequestedOutputCount,
        span: Span,
    ) -> Result<Option<HirExpr>, HirError> {
        // A bound receiver belongs to object/member dispatch, even when its
        // spelling is also the name of a standard or external class.
        let Some(mut class_name) = self.unbound_qualified_member_base(base) else {
            return Ok(None);
        };
        if let AstExpr::Ident(class_alias, _) = base {
            if let Some(imported) =
                self.resolve_imported_class_name_target(class_alias, base.span())?
            {
                class_name = imported;
            } else if let Some(qualified) =
                self.imported_builtin_static_method(class_alias, name, base.span())?
            {
                // An imported standard class with no class declaration whose
                // static method is a builtin named `<package>.<Class>.<method>`
                // (`import matlab.buildtool.tasks.MexTask;
                // MexTask.forEachFile(...)`) calls the same builtin as the
                // fully qualified spelling.
                let call_args = self.lower_call_arguments(args)?;
                return Ok(Some(HirExpr {
                    id: self.alloc_expr_id(),
                    kind: HirExprKind::Call(self.call_for_name(
                        &qualified,
                        call_args,
                        CallSyntax::Plain,
                        requested_outputs,
                        span,
                    )?),
                    span,
                }));
            }
        }
        if self.class_id_for_name(&class_name).is_some() {
            return Ok(None);
        }
        let Some(method) = self
            .external_class_declaration(&class_name)
            .and_then(|declaration| {
                declaration
                    .methods
                    .into_iter()
                    .find(|method| method.name.0 == name)
            })
        else {
            return Ok(None);
        };
        if !method.is_static || method.attributes.access != MemberAccess::Public {
            return Err(HirError::new(format!(
                "method {class_name}.{name} is not accessible as a public static method"
            ))
            .with_span(span));
        }
        let mut call_args = self.lower_call_arguments(args)?;
        if let Some(class_argument) = method.implicit_class_argument {
            call_args.push(HirExpr {
                id: self.alloc_expr_id(),
                kind: HirExprKind::String(StringLiteral(class_argument.display_name().to_owned())),
                span: base.span(),
            });
        }
        let Some(function_name) = method.callable.display_name() else {
            return Err(
                HirError::new(format!("method {class_name}.{name} has no callable name"))
                    .with_span(span),
            );
        };
        Ok(Some(HirExpr {
            id: self.alloc_expr_id(),
            kind: HirExprKind::Call(self.call_for_name(
                &function_name,
                call_args,
                CallSyntax::Plain,
                requested_outputs,
                span,
            )?),
            span,
        }))
    }

    /// The builtin `<import>.<member>` for an imported class name that has no
    /// class declaration: a specific import ending in `class_alias`, else a
    /// wildcard import `<package>.*` with a builtin
    /// `<package>.<class_alias>.<member>`.
    fn imported_builtin_static_method(
        &self,
        class_alias: &str,
        member: &str,
        span: Span,
    ) -> Result<Option<String>, HirError> {
        let imports = self.scoped_imports();
        let specific: Vec<String> = imports
            .iter()
            .filter(|import| {
                !import.wildcard
                    && import.path.0.last().map(|part| part.0.as_str()) == Some(class_alias)
            })
            .map(|import| format!("{}.{member}", Self::qualified_name_string(&import.path)))
            .filter(|qualified| is_builtin(qualified))
            .collect();
        let candidates = if specific.is_empty() {
            imports
                .iter()
                .filter(|import| import.wildcard)
                .map(|import| {
                    format!(
                        "{}.{class_alias}.{member}",
                        Self::qualified_name_string(&import.path)
                    )
                })
                .filter(|qualified| is_builtin(qualified))
                .collect()
        } else {
            specific
        };
        match candidates.len() {
            0 => Ok(None),
            1 => Ok(candidates.into_iter().next()),
            _ => Err(
                HirError::new(format!("ambiguous call target '{class_alias}' via imports"))
                    .with_span(span)
                    .with_identifier(IDENT_IMPORT_AMBIGUOUS),
            ),
        }
    }

    /// The builtin a dotted call name `<Class>.<member>` reaches through an
    /// import of a class with no class declaration, when the name itself is
    /// not a builtin: `MexTask.forEachFile` after
    /// `import matlab.buildtool.tasks.MexTask`.
    pub(super) fn imported_dotted_builtin(
        &self,
        name: &str,
        span: Span,
    ) -> Result<Option<BuiltinId>, HirError> {
        let Some((class_alias, member)) = name.split_once('.') else {
            return Ok(None);
        };
        if self.lookup_binding(class_alias).is_some() || is_builtin(name) {
            return Ok(None);
        }
        Ok(self
            .imported_builtin_static_method(class_alias, member, span)?
            .map(|qualified| {
                runmat_builtins::builtin_id_by_name(&qualified).unwrap_or(BuiltinId(qualified))
            }))
    }
}
