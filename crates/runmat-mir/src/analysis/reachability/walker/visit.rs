use runmat_hir::{CallableIdentity, WorkspaceEffect};

use crate::{
    MirCallArg, MirCallee, MirIndexComponent, MirIndexing, MirOperand, MirPlace, MirRvalue,
    MirStmt, MirStmtKind, MirTerminatorKind,
};

use super::{Certainty, Kind, Reason, Walker};

impl Walker<'_> {
    fn region(&mut self, from: &str, region: crate::MirExpressionRegionRef<'_>) {
        for step in region.steps() {
            match step {
                crate::MirExpressionStep::Let { value, .. } => self.rvalue(from, value),
                crate::MirExpressionStep::CaptureSequence { source, .. } => source
                    .visit_operands(|operand| self.operand(from, operand, Reason::FunctionHandle)),
            }
        }
        self.operand(from, region.result(), Reason::FunctionHandle);
    }

    fn operand(&mut self, from: &str, operand: &MirOperand, reason: Reason) {
        if let MirOperand::FunctionHandle(identity) = operand {
            self.identity(from, identity, reason);
        }
    }

    fn call_arg(&mut self, from: &str, argument: &MirCallArg) {
        match argument {
            MirCallArg::Single(operand) => self.operand(from, operand, Reason::FunctionHandle),
            MirCallArg::Expansion(source) => {
                source
                    .visit_operands(|operand| self.operand(from, operand, Reason::FunctionHandle));
            }
            MirCallArg::CapturedSequence(_) => {}
        }
    }

    fn indexing(&mut self, from: &str, indexing: &MirIndexing) {
        for component in &indexing.components {
            match component {
                MirIndexComponent::Expr(operand) => {
                    self.operand(from, operand, Reason::FunctionHandle)
                }
                MirIndexComponent::ContextualExpr(region) => {
                    self.region(from, crate::MirExpressionRegionRef::Contextual(region))
                }
                MirIndexComponent::PreparedExpr(region) => {
                    self.region(from, crate::MirExpressionRegionRef::Prepared(region))
                }
                MirIndexComponent::Expansion(region) => {
                    for step in &region.steps {
                        match step {
                            crate::MirExpressionStep::Let { value, .. } => self.rvalue(from, value),
                            crate::MirExpressionStep::CaptureSequence { source, .. } => source
                                .visit_operands(|operand| {
                                    self.operand(from, operand, Reason::FunctionHandle)
                                }),
                        }
                    }
                    self.call_arg(from, &region.argument);
                }
                MirIndexComponent::Colon => {}
            }
        }
    }

    fn place(&mut self, from: &str, place: &MirPlace) {
        match place {
            MirPlace::Member(base, _) => self.place(from, base),
            MirPlace::DynamicMember(base, member) => {
                self.place(from, base);
                self.operand(from, member, Reason::FunctionHandle);
            }
            MirPlace::Index(base, indexing) => {
                self.place(from, base);
                self.indexing(from, indexing);
            }
            MirPlace::Local(_) | MirPlace::Binding(_) => {}
        }
    }

    fn rvalue(&mut self, from: &str, value: &MirRvalue) {
        match value {
            MirRvalue::Use(value) | MirRvalue::Spawn(value) => {
                self.operand(from, value, Reason::FunctionHandle);
            }
            MirRvalue::Unary(operator, value) => {
                self.operand(from, value, Reason::FunctionHandle);
                self.operator(from, *operator);
            }
            MirRvalue::Binary(left, operator, right) => {
                self.operand(from, left, Reason::FunctionHandle);
                self.operand(from, right, Reason::FunctionHandle);
                self.operator(from, *operator);
            }
            MirRvalue::ShortCircuit {
                left,
                right_temps,
                right,
                ..
            } => {
                self.operand(from, left, Reason::FunctionHandle);
                for statement in right_temps {
                    self.statement(from, statement);
                }
                self.operand(from, right, Reason::FunctionHandle);
            }
            MirRvalue::Range { start, step, end } => {
                self.operand(from, start, Reason::FunctionHandle);
                if let Some(step) = step {
                    self.operand(from, step, Reason::FunctionHandle);
                }
                self.operand(from, end, Reason::FunctionHandle);
            }
            MirRvalue::Call(call) => {
                let dynamic_target_builtin = match &call.callee {
                    MirCallee::Static(CallableIdentity::Builtin(id))
                        if id.0.eq_ignore_ascii_case("feval")
                            || id.0.eq_ignore_ascii_case("str2func") =>
                    {
                        Some(id.0.as_str())
                    }
                    _ => None,
                };
                match &call.callee {
                    MirCallee::Static(identity) => {
                        self.identity(from, identity, Reason::DirectCall);
                    }
                    MirCallee::Dynamic(operand) => match operand {
                        MirOperand::FunctionHandle(identity) => {
                            self.identity(from, identity, Reason::FunctionHandle);
                        }
                        MirOperand::Constant(crate::MirConstant::String(value)) => {
                            self.resolve_named_dynamic(
                                from,
                                &value.runtime_text(),
                                "constant string dynamic call",
                            );
                        }
                        MirOperand::Constant(crate::MirConstant::Symbol(value)) => {
                            self.resolve_named_dynamic(
                                from,
                                &value.0,
                                "constant symbol dynamic call",
                            );
                        }
                        MirOperand::Local(_) | MirOperand::Constant(_) => {
                            self.unknown_dynamic(from, "runtime call target is not finite");
                        }
                    },
                    MirCallee::SuperConstructor { super_class, .. } => {
                        self.class(from, super_class, Reason::SuperDispatch);
                    }
                    MirCallee::SuperMethod {
                        super_class,
                        method,
                        ..
                    } => self.named_dynamic(
                        from,
                        Kind::Method,
                        format!("{super_class}.{method}"),
                        "super method dispatch",
                    ),
                }
                if let Some(name) = dynamic_target_builtin {
                    if let Some(target) = call.args.first() {
                        if let Some(operand) = target.operand() {
                            self.dynamic_target(from, operand, &format!("{name} target"));
                        } else {
                            self.unknown_dynamic(
                                from,
                                &format!("{name} target is a value sequence"),
                            );
                        }
                    } else {
                        self.unknown_dynamic(from, &format!("{name} target is absent"));
                    }
                }
                for argument in &call.args {
                    self.call_arg(from, argument);
                }
            }
            MirRvalue::Aggregate {
                kind,
                row_lengths,
                elements,
            } => {
                // Matrix construction can dispatch once per nonempty row,
                // then again to stack multiple rows. Cells use separate storage.
                if matches!(kind, crate::MirAggregateKind::Tensor) {
                    for (name, needed) in [
                        ("horzcat", !elements.is_empty()),
                        ("vertcat", row_lengths.len() > 1),
                    ] {
                        if needed {
                            self.builtin_reference(
                                from,
                                name,
                                Certainty::FiniteDynamic,
                                Reason::OperatorDispatch,
                                Some("matrix literal".into()),
                            );
                        }
                    }
                }
                for element in elements {
                    if let Some(operand) = element.operand() {
                        self.operand(from, operand, Reason::FunctionHandle);
                    }
                }
            }
            MirRvalue::StructLiteral { fields } => {
                for (_, value) in fields {
                    self.operand(from, value, Reason::FunctionHandle);
                }
            }
            MirRvalue::ObjectLiteral { class_name, fields } => {
                if let Ok(class_identity) =
                    runmat_types::ClassIdentity::from_qualified_name(class_name)
                {
                    self.class(from, &class_identity, Reason::ClassReference);
                }
                for (_, value) in fields {
                    self.operand(from, value, Reason::FunctionHandle);
                }
            }
            MirRvalue::Index { base, indexing } => {
                self.operand(from, base, Reason::FunctionHandle);
                self.indexing(from, indexing);
            }
            MirRvalue::SubscriptChain(chain) => {
                self.operand(from, &chain.root, Reason::FunctionHandle);
                for step in &chain.steps {
                    match step {
                        crate::MirSubscriptStep::Index(indexing) => self.indexing(from, indexing),
                        crate::MirSubscriptStep::DottedInvoke {
                            arguments,
                            semantic_fallback,
                            ..
                        } => {
                            if let Some(identity) = semantic_fallback {
                                match identity.as_ref() {
                                    CallableIdentity::BoundFunction(function)
                                    | CallableIdentity::AnonymousFunction(function)
                                    | CallableIdentity::ExternalFunction { function, .. } => {
                                        self.retain_function(
                                            *function,
                                            Certainty::FiniteDynamic,
                                            Some(from.into()),
                                            Reason::MethodDispatch,
                                            identity.display_name(),
                                        );
                                    }
                                    other => self.identity(from, other, Reason::MethodDispatch),
                                }
                            }
                            for argument in arguments {
                                match argument {
                                    crate::MirDottedInvokeArgument::Colon => {}
                                    crate::MirDottedInvokeArgument::Contextual(region) => self
                                        .region(
                                            from,
                                            crate::MirExpressionRegionRef::Contextual(region),
                                        ),
                                    crate::MirDottedInvokeArgument::Call(region) => {
                                        for step in &region.steps {
                                            match step {
                                                crate::MirExpressionStep::Let { value, .. } => {
                                                    self.rvalue(from, value)
                                                }
                                                crate::MirExpressionStep::CaptureSequence {
                                                    source,
                                                    ..
                                                } => source.visit_operands(|operand| {
                                                    self.operand(
                                                        from,
                                                        operand,
                                                        Reason::FunctionHandle,
                                                    )
                                                }),
                                            }
                                        }
                                        self.call_arg(from, &region.argument);
                                    }
                                }
                            }
                        }
                        crate::MirSubscriptStep::DynamicMember(member) => {
                            self.operand(from, member, Reason::FunctionHandle)
                        }
                        crate::MirSubscriptStep::PreparedDynamicMember(region) => {
                            self.region(from, crate::MirExpressionRegionRef::Prepared(region))
                        }
                        crate::MirSubscriptStep::Member(_) => {}
                    }
                }
            }
            MirRvalue::Member { base, .. } => self.operand(from, base, Reason::FunctionHandle),
            MirRvalue::DynamicMember { base, member, .. } => {
                self.operand(from, base, Reason::FunctionHandle);
                self.operand(from, member, Reason::FunctionHandle);
            }
            MirRvalue::WorkspaceFirstStaticProperty { class_name, .. } => {
                self.class(from, class_name, Reason::ClassReference);
            }
            MirRvalue::MetaClass(class_name) => {
                if let Ok(class_identity) =
                    runmat_types::ClassIdentity::from_qualified_name(class_name)
                {
                    self.class(from, &class_identity, Reason::ClassReference);
                }
            }
            MirRvalue::Future { function, args, .. } => {
                self.retain_function(
                    *function,
                    Certainty::Definite,
                    Some(from.into()),
                    Reason::FutureCall,
                    None,
                );
                for argument in args {
                    self.call_arg(from, argument);
                }
            }
            MirRvalue::ExternalFuture {
                function,
                display_name,
                args,
                ..
            } => {
                self.identity(
                    from,
                    &CallableIdentity::ExternalFunction {
                        function: *function,
                        display_name: display_name.clone(),
                    },
                    Reason::FutureCall,
                );
                for argument in args {
                    self.call_arg(from, argument);
                }
            }
            MirRvalue::Distributed(operation) => {
                for operand in operation.operands() {
                    self.operand(from, operand, Reason::FunctionHandle);
                }
            }
            MirRvalue::Collective(operation) => {
                for operand in operation.operands() {
                    self.operand(from, operand, Reason::FunctionHandle);
                }
                if let Some(operator) = operation.operator() {
                    self.operator(from, operator);
                }
            }
            MirRvalue::Colon | MirRvalue::End => {}
        }
    }

    pub(super) fn statement(&mut self, from: &str, statement: &MirStmt) {
        match &statement.kind {
            MirStmtKind::PrepareFixedAssignment(owner) => {
                for step in owner.steps() {
                    match step {
                        crate::MirExpressionStep::Let { value, .. } => self.rvalue(from, value),
                        crate::MirExpressionStep::CaptureSequence { source, .. } => source
                            .visit_operands(|operand| {
                                self.operand(from, operand, Reason::FunctionHandle)
                            }),
                    }
                }
                owner.visit_external_operands(|operand| {
                    self.operand(from, operand, Reason::FunctionHandle)
                });
            }
            MirStmtKind::PreparedAssign { value, .. } => self.rvalue(from, value),
            MirStmtKind::Assign { place, value } => {
                self.place(from, place);
                self.rvalue(from, value);
            }
            MirStmtKind::MultiAssign { targets, value } => {
                for target in &targets.targets {
                    match target {
                        crate::MirOutputTarget::Place(place) => self.place(from, place),
                        crate::MirOutputTarget::Sequence(target) => {
                            self.sequence_target(from, target)
                        }
                        crate::MirOutputTarget::Discard => {}
                    }
                }
                self.rvalue(from, value);
            }
            MirStmtKind::SequenceAssign { target, value } => {
                match target {
                    crate::MirSequenceTarget::Member { base, .. } => self.place(from, base),
                    crate::MirSequenceTarget::DynamicMember { base, member } => {
                        self.place(from, base);
                        self.operand(from, member, Reason::FunctionHandle);
                    }
                    crate::MirSequenceTarget::CellContents { base, indexing } => {
                        self.place(from, base);
                        self.indexing(from, indexing);
                    }
                }
                self.rvalue(from, value);
            }
            MirStmtKind::CaptureSequence { source, .. } => {
                source
                    .visit_operands(|operand| self.operand(from, operand, Reason::FunctionHandle));
            }
            MirStmtKind::Expr(value) => self.rvalue(from, value),
            MirStmtKind::PlaceMutation(mutation) => self.place(from, &mutation.place),
            MirStmtKind::WorkspaceEffect { effect, bindings } => {
                let (kind, reason, family) = match effect {
                    WorkspaceEffect::MutatesGlobal => {
                        (Kind::GlobalState, Reason::WorkspaceGlobal, "global")
                    }
                    WorkspaceEffect::MutatesPersistent => (
                        Kind::PersistentState,
                        Reason::WorkspacePersistent,
                        "persistent",
                    ),
                    _ => return,
                };
                for local in bindings {
                    let binding = self
                        .current_function
                        .and_then(|function| self.assembly.bodies.get(&function))
                        .into_iter()
                        .flat_map(|body| &body.locals)
                        .find(|candidate| candidate.id == *local)
                        .and_then(|local| local.binding);
                    let symbol = binding
                        .and_then(|binding| self.names.bindings.get(&binding).cloned())
                        .unwrap_or_else(|| format!("local#{}", local.0));
                    let id = format!("{family}:{symbol}");
                    self.node(
                        id.clone(),
                        kind.clone(),
                        "workspace".into(),
                        symbol,
                        Certainty::Definite,
                    );
                    self.edge(Some(from.into()), id, Certainty::Definite, reason, None);
                }
            }
            MirStmtKind::StatementOutput(_) | MirStmtKind::EnvironmentEffect(_) => {}
        }
    }

    fn sequence_target(&mut self, from: &str, target: &crate::MirSequenceTarget) {
        match target {
            crate::MirSequenceTarget::Member { base, .. } => self.place(from, base),
            crate::MirSequenceTarget::DynamicMember { base, member } => {
                self.place(from, base);
                self.operand(from, member, Reason::FunctionHandle);
            }
            crate::MirSequenceTarget::CellContents { base, indexing } => {
                self.place(from, base);
                self.indexing(from, indexing);
            }
        }
    }

    pub(super) fn terminator(&mut self, from: &str, terminator: &MirTerminatorKind) {
        match terminator {
            MirTerminatorKind::Branch { cond, .. } => {
                self.operand(from, cond, Reason::FunctionHandle);
            }
            MirTerminatorKind::Switch { discr, cases, .. } => {
                self.operand(from, discr, Reason::FunctionHandle);
                for (case, _) in cases {
                    self.operand(from, case, Reason::FunctionHandle);
                }
            }
            MirTerminatorKind::For { iterable, .. }
            | MirTerminatorKind::ParFor { iterable, .. } => self.rvalue(from, iterable),
            MirTerminatorKind::Spmd { header, .. } => match header.as_ref() {
                crate::parallel::MirSpmdHeader::Default => {}
                crate::parallel::MirSpmdHeader::One(a) => self.rvalue(from, a),
                crate::parallel::MirSpmdHeader::Two(a, b) => {
                    self.rvalue(from, a);
                    self.rvalue(from, b);
                }
                crate::parallel::MirSpmdHeader::Three(a, b, c) => {
                    self.rvalue(from, a);
                    self.rvalue(from, b);
                    self.rvalue(from, c);
                }
            },
            MirTerminatorKind::Return(values) => {
                for value in values {
                    self.operand(from, value, Reason::FunctionHandle);
                }
            }
            MirTerminatorKind::Await { future, result, .. } => {
                self.operand(from, future, Reason::FunctionHandle);
                if let Some(result) = result {
                    self.place(from, result);
                }
            }
            MirTerminatorKind::Goto(_)
            | MirTerminatorKind::TryCatch { .. }
            | MirTerminatorKind::Unreachable => {}
        }
        if let MirTerminatorKind::ParFor {
            maximum_workers: Some(maximum_workers),
            ..
        } = terminator
        {
            self.rvalue(from, maximum_workers);
        }
    }
}
