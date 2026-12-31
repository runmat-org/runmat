mod deferred;

use crate::bytecode::instr::{
    AuthoredFreeCallOutputs, AuthoredFreeCallTarget, BytecodeClassMethod, BytecodeClassProperty,
    PropertyDefaultLiteral,
};
use crate::bytecode::StochasticSourceOperand;
use crate::call::builtins::is_vm_intrinsic_builtin;
use crate::compiler::CompileError;
use crate::instr::Instr;
use crate::layout::VmAssemblyLayout;
use runmat_builtins::{self, Type};
use runmat_hir::{
    BindingId, CallSyntax, CallableFallbackPolicy, CallableIdentity, EntrypointId, FunctionId,
    HirAssembly, IndexKind, IndexResultContext, OperatorKind, RequestedOutputCount,
};
use runmat_mir::{
    BasicBlockId, MirAggregateKind, MirAssembly, MirBody, MirCall, MirCallArg, MirCallee,
    MirConstant, MirIndexComponent, MirIndexPlan, MirIndexing, MirOperand, MirOutputTarget,
    MirPlace, MirPlaceMutation, MirRvalue, MirShortCircuitOp, MirStmt, MirStmtKind,
    MirTerminatorKind,
};
use runmat_runtime::call::arguments::{ArgumentExpansionSpec, ArgumentSpec};
use std::collections::HashMap;

mod aggregate_construction;
mod stochastic_evolution;
mod subscript_path;

#[derive(Clone)]
pub struct ClassRegistration {
    display: Option<runmat_types::DisplayAttributeFacts>,
    name: runmat_types::ClassIdentity,
    super_class: Option<runmat_types::ClassIdentity>,
    inferior_classes: Vec<runmat_types::ClassIdentity>,
    direct_superclasses: Option<crate::bytecode::instr::BytecodeDirectSuperclasses>,
    is_sealed: bool,
    is_abstract: bool,
    properties: Vec<BytecodeClassProperty>,
    methods: Vec<BytecodeClassMethod>,
    events: Vec<runmat_types::EventDeclaration>,
    enumerations: Vec<runmat_types::EnumerationDeclaration>,
}

impl ClassRegistration {
    fn into_instruction(self) -> Instr {
        Instr::RegisterClass {
            display: self.display,
            name: self.name,
            super_class: self.super_class,
            inferior_classes: self.inferior_classes,
            direct_superclasses: self.direct_superclasses,
            is_sealed: self.is_sealed,
            is_abstract: self.is_abstract,
            properties: self.properties,
            methods: self.methods,
            events: self.events,
            enumerations: self.enumerations,
        }
    }
}
type MirCellSelectorCompileResult = (usize, bool);

#[derive(Clone, Copy)]
enum ResolvedCallOutputCount {
    Fixed(usize),
    FromSlot(usize),
}

impl ResolvedCallOutputCount {
    fn require_fixed(self, compiler: &Compiler, message: &str) -> Result<usize, CompileError> {
        match self {
            ResolvedCallOutputCount::Fixed(count) => Ok(count),
            ResolvedCallOutputCount::FromSlot(_) => Err(compiler.compile_error(message)),
        }
    }
}

pub struct Compiler {
    pub instructions: Vec<Instr>,
    pub catch_scopes: Vec<Option<runmat_mir::CatchScopeId>>,
    pub instr_spans: Vec<runmat_hir::Span>,
    pub call_arg_spans: Vec<Option<Vec<runmat_hir::Span>>>,
    pub var_count: usize,
    pub imports: Vec<(Vec<String>, bool)>,
    pub var_types: Vec<Type>,
    pub layout: Option<VmAssemblyLayout>,
    pub function: Option<FunctionId>,
    source: Option<runmat_types::ProgramSourceId>,
    pub body: Option<MirBody>,
    aggregate_proof: Option<aggregate_construction::ProofIndex>,
    pub class_registrations: Vec<ClassRegistration>,
    current_span: Option<runmat_hir::Span>,
    current_catch_scope: Option<runmat_mir::CatchScopeId>,
    pending_place_mutation: Option<MirPlaceMutation>,
    index_end_context: Option<IndexEndContext>,
    frozen_initializer: Option<FrozenInitializerFrame>,
}

struct FrozenInitializerFrame {
    receiver: usize,
    initialized: usize,
    class: runmat_types::ClassIdentity,
    parent: runmat_types::ClassIdentity,
    consumed_template: bool,
}

/// The innermost selector owns `end`, regardless of how its receiver is prepared.
#[derive(Clone)]
enum IndexEndContext {
    Prepared {
        component: usize,
        preceding: usize,
        expansion_slots: Vec<usize>,
    },
    Contextual(usize),
    Subscript {
        component: usize,
        component_count: usize,
        preceding: usize,
        expansion_slots: Vec<usize>,
    },
}

struct SpanGuard {
    compiler: *mut Compiler,
    prev: Option<runmat_hir::Span>,
}

const IDENT_MIR_CELL_EXPAND_PLAN_INVALID: &str = "RunMat:MirCellExpandPlanInvalid";
const IDENT_MIR_PAREN_CELL_PLAN_INVALID: &str = "RunMat:MirParenCellPlanInvalid";
const IDENT_MIR_SCALAR_INDEX_PLAN_INVALID: &str = "RunMat:MirScalarIndexPlanInvalid";
const IDENT_MIR_SLICE_INDEX_PLAN_INVALID: &str = "RunMat:MirSliceIndexPlanInvalid";
const IDENT_MIR_CELL_INDEX_PLAN_INVALID: &str = "RunMat:MirCellIndexPlanInvalid";
const IDENT_MIR_CELL_INDEX_CONTEXT_INVALID: &str = "RunMat:MirCellIndexContextInvalid";
const IDENT_MIR_INDEX_CONTEXT_INVALID: &str = "RunMat:MirIndexContextInvalid";
const IDENT_MIR_SUBSCRIPT_CHAIN_INVALID: &str = "RunMat:MirSubscriptChainInvalid";
const IDENT_MIR_MULTI_ASSIGN_OUTPUT_COUNT_MISMATCH: &str =
    "RunMat:MirMultiAssignOutputCountMismatch";
const IDENT_MIR_DELETE_ASSIGNMENT_RHS_INVALID: &str = "RunMat:MirDeleteAssignmentRhsInvalid";
const IDENT_MIR_DELETE_ASSIGNMENT_PLACE_MISMATCH: &str = "RunMat:MirDeleteAssignmentPlaceMismatch";
const IDENT_MIR_DELETE_ASSIGNMENT_TARGET_INVALID: &str = "RunMat:MirDeleteAssignmentTargetInvalid";
const IDENT_MIR_DELETE_ASSIGNMENT_INDEX_KIND_INVALID: &str =
    "RunMat:MirDeleteAssignmentIndexKindInvalid";
const IDENT_MIR_DELETE_ASSIGNMENT_CONTEXT_INVALID: &str =
    "RunMat:MirDeleteAssignmentContextInvalid";
const IDENT_MIR_DELETION_CONTEXT_WITHOUT_DELETE_INVALID: &str =
    "RunMat:MirDeletionContextWithoutDeleteInvalid";
const IDENT_MIR_DELETE_ASSIGNMENT_CREATION_POLICY_INVALID: &str =
    "RunMat:MirDeleteAssignmentCreationPolicyInvalid";
const IDENT_MIR_AGGREGATE_SHAPE_INVALID: &str = "RunMat:MirAggregateShapeInvalid";
const IDENT_MIR_OPERATOR_UNSUPPORTED: &str = "RunMat:MirOperatorUnsupported";
const IDENT_MIR_BUILTIN_UNKNOWN: &str = "RunMat:MirBuiltinUnknown";
const IDENT_MIR_NUMBER_LITERAL_INVALID: &str = "RunMat:MirNumberLiteralInvalid";
const IDENT_MIR_CONSTANT_UNKNOWN: &str = "RunMat:MirConstantUnknown";
const IDENT_MIR_FUNCTION_HANDLE_NAME_MISSING: &str = "RunMat:MirFunctionHandleNameMissing";
const IDENT_MIR_CALL_TARGET_NAME_INVALID: &str = "RunMat:MirCallTargetNameInvalid";
const IDENT_MIR_CALL_FALLBACK_POLICY_UNSUPPORTED: &str = "RunMat:MirCallFallbackPolicyUnsupported";
const IDENT_MIR_METHOD_FALLBACK_POLICY_UNSUPPORTED: &str =
    "RunMat:MirMethodFallbackPolicyUnsupported";
const IDENT_MIR_METHOD_CALL_CALLEE_INVALID: &str = "RunMat:MirMethodCallCalleeInvalid";
const IDENT_MIR_METHOD_CALL_RECEIVER_MISSING: &str = "RunMat:MirMethodCallReceiverMissing";

fn imported_handle_runtime_name(path: &runmat_hir::DefPath) -> Option<String> {
    let item_name = path.item.last().map(|item| item.display_name())?;
    let item_name = item_name.trim();
    if item_name.is_empty() {
        return None;
    }
    let module_leaf = path.module.0.last()?;
    let module_leaf_name = module_leaf.0.trim();
    if module_leaf_name.is_empty() || module_leaf_name != item_name {
        return None;
    }
    let mut segments = Vec::with_capacity(path.module.0.len());
    for segment in &path.module.0 {
        let normalized = segment.0.trim();
        if normalized.is_empty() {
            return None;
        }
        segments.push(normalized.to_string());
    }
    Some(segments.join("."))
}

fn mir_indexing_context_matches(actual: IndexResultContext, expected: IndexResultContext) -> bool {
    actual == expected
        || (expected == IndexResultContext::AssignmentTarget
            && actual == IndexResultContext::DeletionTarget)
}

fn hir_function_imports(hir: &HirAssembly, function: FunctionId) -> Vec<(Vec<String>, bool)> {
    let Some(hir_function) = hir
        .functions
        .iter()
        .find(|candidate| candidate.id == function)
    else {
        return Vec::new();
    };
    hir_function
        .imports
        .iter()
        .map(|import| {
            (
                import.path.0.iter().map(|part| part.0.clone()).collect(),
                import.wildcard,
            )
        })
        .collect()
}

fn hir_class_registrations(hir: &HirAssembly, mir: &MirAssembly) -> Vec<ClassRegistration> {
    hir_class_registrations_for_source(hir, mir, None)
}

fn hir_class_registrations_for_source(
    hir: &HirAssembly,
    mir: &MirAssembly,
    source: Option<runmat_types::ProgramSourceId>,
) -> Vec<ClassRegistration> {
    hir.classes
        .iter()
        .filter(|class| {
            source.is_none_or(|source| {
                hir.modules
                    .get(class.module.0)
                    .is_some_and(|module| module.source_id == source)
            })
        })
        .map(|class| {
            let name = runmat_types::ClassIdentity::from_qualified_name(&class.declaration.name)
                .expect("HIR class declaration must have a canonical identity");
            let mut super_class = class
                .declaration
                .inheritance
                .builtin_super_class
                .as_ref()
                .or(class.declaration.inheritance.declared_super_class.as_ref())
                .map(|name| {
                    runmat_types::ClassIdentity::new(name.clone())
                        .expect("HIR superclass must have a canonical identity")
                })
                .or_else(|| {
                    class
                        .declaration
                        .inheritance
                        .resolved_super_class
                        .and_then(|class_id| {
                            hir.classes
                                .iter()
                                .find(|candidate| candidate.declaration.id == class_id)
                                .map(|super_class| {
                                    runmat_types::ClassIdentity::from_qualified_name(
                                        &super_class.declaration.name,
                                    )
                                    .expect("resolved superclass must have a canonical identity")
                                })
                        })
                });
            if super_class.is_none()
                && class.declaration.inheritance.direct_superclasses.is_none()
                && matches!(class.declaration.kind, runmat_hir::ClassKind::Handle)
            {
                super_class = Some(runmat_types::standard::HANDLE.owned());
            }
            let properties = class
                .declaration
                .display_declaration()
                .declared_properties()
                .map(|property| {
                    let name = property.name();
                    let attributes = property.attributes();
                    let default = mir
                        .class_property_defaults
                        .iter()
                        .find(|candidate| {
                            candidate.class == class.declaration.id && candidate.property == *name
                        })
                        .map(|candidate| property_default_literal(&candidate.literal));
                    BytecodeClassProperty {
                        events: attributes.events,
                        is_transient: attributes.is_transient,
                        name: name.clone(),
                        is_hidden: property.declared_hidden(),
                        is_abstract: property.declared_abstract(),
                        is_static: attributes.is_static,
                        is_constant: attributes.is_constant,
                        is_dependent: attributes.is_dependent,
                        default_literal: default,
                        get_access: attributes.get_access.clone(),
                        set_access: attributes.set_access.clone(),
                    }
                })
                .collect();
            let methods = class
                .declaration
                .methods
                .iter()
                .map(|method| {
                    let function_name = hir
                        .functions
                        .iter()
                        .find(|function| function.id == method.function)
                        .map(|function| function.name.0.clone())
                        .unwrap_or_else(|| method.name.0.clone());
                    BytecodeClassMethod {
                        display: Some(method.display_attributes()),
                        name: method.name.clone(),
                        function_name,
                        role: method.role,
                        is_static: method.is_static,
                        is_abstract: method.attributes.is_abstract,
                        is_sealed: method.attributes.is_sealed,
                        access: method.attributes.access.clone(),
                    }
                })
                .collect();
            let enumerations = class.declaration.enumerations.clone();
            let events = class.declaration.events.clone();
            ClassRegistration {
                display: Some(class.declaration.display_declaration().attributes()),
                name,
                super_class,
                inferior_classes: class.declaration.inferior_classes(),
                direct_superclasses: class
                    .declaration
                    .inheritance
                    .direct_superclasses
                    .as_ref()
                    .map(
                        |direct| crate::bytecode::instr::BytecodeDirectSuperclasses {
                            names: direct.names.clone(),
                            handle_compatible: direct.handle_compatible,
                        },
                    ),
                is_sealed: class.declaration.is_sealed,
                is_abstract: class.declaration.is_abstract,
                properties,
                methods,
                events,
                enumerations,
            }
        })
        .collect()
}

fn property_default_literal(
    literal: &runmat_mir::MirClassDefaultLiteral,
) -> PropertyDefaultLiteral {
    use runmat_mir::MirClassDefaultLiteral as Mir;
    let elements = |elements: &[Mir]| elements.iter().map(property_default_literal).collect();
    match literal {
        Mir::Struct(fields) => PropertyDefaultLiteral::Struct(
            fields
                .iter()
                .map(|(key, v)| (key.clone(), property_default_literal(v)))
                .collect(),
        ),
        Mir::EmptyDatetime => PropertyDefaultLiteral::EmptyDatetime,
        Mir::EmptyDuration => PropertyDefaultLiteral::EmptyDuration,
        Mir::EmptyMap => PropertyDefaultLiteral::EmptyMap,
        Mir::Num(value) => PropertyDefaultLiteral::Num(*value),
        Mir::Int(value) => PropertyDefaultLiteral::Int(runmat_value::IntValue::from(value)),
        Mir::Bool(value) => PropertyDefaultLiteral::Bool(*value),
        Mir::String(value) => PropertyDefaultLiteral::String(value.clone()),
        Mir::CharRow(value) => PropertyDefaultLiteral::CharRow(value.clone()),
        Mir::Matrix {
            rows,
            cols,
            elements: items,
        } => PropertyDefaultLiteral::Matrix {
            rows: *rows,
            cols: *cols,
            elements: elements(items),
        },
        Mir::Cell {
            rows,
            cols,
            elements: items,
        } => PropertyDefaultLiteral::Cell {
            rows: *rows,
            cols: *cols,
            elements: elements(items),
        },
    }
}

pub(crate) fn class_declaration_instructions(
    hir: &HirAssembly,
    mir: &MirAssembly,
    source: Option<runmat_types::ProgramSourceId>,
) -> Vec<Instr> {
    hir_class_registrations_for_source(hir, mir, source)
        .into_iter()
        .map(ClassRegistration::into_instruction)
        .collect()
}

impl SpanGuard {
    fn new(compiler: &mut Compiler, span: runmat_hir::Span) -> Self {
        let prev = compiler.current_span;
        compiler.current_span = Some(span);
        Self {
            compiler: compiler as *mut Compiler,
            prev,
        }
    }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        unsafe {
            if let Some(compiler) = self.compiler.as_mut() {
                compiler.current_span = self.prev;
            }
        }
    }
}

impl Compiler {
    pub fn new(
        hir: &HirAssembly,
        mir: &MirAssembly,
        layout: VmAssemblyLayout,
        entrypoint: EntrypointId,
    ) -> Result<Self, CompileError> {
        let entrypoint_layout = layout.entrypoints.get(&entrypoint).ok_or_else(|| {
            CompileError::new(format!("missing VM layout for entrypoint {entrypoint:?}"))
        })?;
        let function_layout = layout
            .functions
            .get(&entrypoint_layout.target)
            .ok_or_else(|| {
                CompileError::new(format!(
                    "missing VM layout for entrypoint target {:?}",
                    entrypoint_layout.target
                ))
            })?;
        if !hir
            .functions
            .iter()
            .any(|f| f.id == entrypoint_layout.target)
        {
            return Err(CompileError::new(format!(
                "missing HIR function {:?}",
                entrypoint_layout.target
            )));
        }
        let body = mir
            .bodies
            .get(&entrypoint_layout.target)
            .ok_or_else(|| {
                CompileError::new(format!(
                    "missing MIR body for function {:?}",
                    entrypoint_layout.target
                ))
            })?
            .clone();
        let function = entrypoint_layout.target;

        let var_count = function_layout.local_count;
        let mut var_types = Vec::new();
        var_types.resize(var_count, Type::Unknown);

        Ok(Self {
            instructions: Vec::new(),
            catch_scopes: Vec::new(),
            instr_spans: Vec::new(),
            call_arg_spans: Vec::new(),
            var_count,
            imports: hir_function_imports(hir, function),
            var_types,
            layout: Some(layout),
            function: Some(function),
            source: mir.functions.get(&function).map(|metadata| metadata.source),
            body: Some(body),
            aggregate_proof: None,
            class_registrations: hir_class_registrations(hir, mir),
            current_span: None,
            current_catch_scope: None,
            pending_place_mutation: None,
            index_end_context: None,
            frozen_initializer: None,
        })
    }

    pub fn new_for_function(
        hir: &HirAssembly,
        mir: &MirAssembly,
        layout: VmAssemblyLayout,
        function: FunctionId,
    ) -> Result<Self, CompileError> {
        let function_layout = layout.functions.get(&function).ok_or_else(|| {
            CompileError::new(format!("missing VM layout for function {function:?}"))
        })?;
        if !hir.functions.iter().any(|f| f.id == function) {
            return Err(CompileError::new(format!(
                "missing HIR function {function:?}"
            )));
        }
        let body = mir
            .bodies
            .get(&function)
            .ok_or_else(|| {
                CompileError::new(format!("missing MIR body for function {function:?}"))
            })?
            .clone();

        let var_count = function_layout.local_count;
        let mut var_types = Vec::new();
        var_types.resize(var_count, Type::Unknown);

        Ok(Self {
            instructions: Vec::new(),
            catch_scopes: Vec::new(),
            instr_spans: Vec::new(),
            call_arg_spans: Vec::new(),
            var_count,
            imports: hir_function_imports(hir, function),
            var_types,
            layout: Some(layout),
            function: Some(function),
            source: mir.functions.get(&function).map(|metadata| metadata.source),
            body: Some(body),
            aggregate_proof: None,
            class_registrations: hir_class_registrations(hir, mir),
            current_span: None,
            current_catch_scope: None,
            pending_place_mutation: None,
            index_end_context: None,
            frozen_initializer: None,
        })
    }

    pub fn compile(&mut self) -> Result<(), CompileError> {
        self.compile_function_body(None)
    }

    pub(crate) fn compile_selected_ordered_body(
        &mut self,
        ordered: &runmat_mir::MirFunctionInputLayout<'_>,
    ) -> Result<(), CompileError> {
        self.compile_function_body(Some(ordered))
    }

    fn compile_function_body(
        &mut self,
        ordered: Option<&runmat_mir::MirFunctionInputLayout<'_>>,
    ) -> Result<(), CompileError> {
        let Some(function) = self.function else {
            return Err(CompileError::new("compiler missing selected function"));
        };
        if self.layout.is_none() {
            return Err(CompileError::new("compiler missing VM layout"));
        }
        if !self
            .layout
            .as_ref()
            .is_some_and(|layout| layout.functions.contains_key(&function))
        {
            return Err(CompileError::new(format!(
                "missing VM layout for selected function {function:?}"
            )));
        }
        let body = self
            .body
            .clone()
            .ok_or_else(|| CompileError::new("compiler missing MIR body"))?;
        match (body.abi.ordered_inputs.is_some(), ordered) {
            (false, None) => {}
            (true, Some(checked))
                if checked.body().function == function && checked.body().abi == body.abi => {}
            (true, None) => {
                return Err(CompileError::new(
                    "MIR function requires ordered executable input support",
                ));
            }
            _ => {
                return Err(CompileError::new(
                    "selected ordered inputs do not belong to the compiled MIR function",
                ));
            }
        }
        body.validate_expression_regions().map_err(|error| {
            CompileError::new(format!("invalid MIR expression region: {error}"))
        })?;
        // A malformed statement chain reports its typed identifier before
        // the statement-output check classifies the statement by its steps.
        for statement in body.blocks.iter().flat_map(|block| &block.statements) {
            if let MirStmtKind::Expr(MirRvalue::SubscriptChain(chain)) = &statement.kind {
                self.validate_subscript_chain(chain)?;
            }
        }
        body.validate_statement_outputs()
            .map_err(|error| CompileError::new(format!("invalid MIR statement output: {error}")))?;
        self.aggregate_proof = None;

        for registration in self.class_registrations.clone() {
            self.emit(registration.into_instruction());
        }
        for (path, wildcard) in self.imports.clone() {
            self.emit(Instr::RegisterImport { path, wildcard });
        }
        if let Some(initialized) = self
            .frozen_initializer
            .as_ref()
            .map(|frame| frame.initialized)
        {
            self.emit_raw(Instr::LoadBool(false));
            self.emit_raw(Instr::StoreVar(initialized));
        }
        self.compile_mir_body(&body)?;
        if self
            .frozen_initializer
            .as_ref()
            .is_some_and(|frame| !frame.consumed_template)
        {
            return Err(self
                .compile_error("selected frozen superclass initializer has no semantic template"));
        }
        Ok(())
    }

    /// Select the original instance output, not a name or a user local. The
    /// frozen compiler has already checked source and direct class ownership.
    pub(crate) fn select_frozen_initializer(
        &mut self,
        class: &runmat_types::ClassIdentity,
        parent: &runmat_types::ClassIdentity,
    ) -> Result<(), CompileError> {
        let binding = self
            .body
            .as_ref()
            .and_then(|body| body.abi.fixed_output_bindings().next())
            .copied()
            .ok_or_else(|| {
                self.compile_error("frozen constructor has no instance output binding")
            })?;
        let receiver = self.binding_slot(binding)?;
        self.frozen_initializer = Some(FrozenInitializerFrame {
            receiver,
            initialized: self.alloc_temp(),
            class: class.clone(),
            parent: parent.clone(),
            consumed_template: false,
        });
        Ok(())
    }

    fn ensure_frozen_initializer(&mut self) {
        let Some(frame) = self.frozen_initializer.as_ref() else {
            return;
        };
        let initialized = frame.initialized;
        let call = Instr::CallSuperConstructorMulti {
            current_class: frame.class.clone(),
            super_class: frame.parent.clone(),
            arg_count: 0,
            out_count: 1,
        };
        self.emit_raw(Instr::LoadVar(initialized));
        let initialize = self.emit_raw(Instr::JumpIfFalse(usize::MAX));
        let done = self.emit_raw(Instr::Jump(usize::MAX));
        self.patch(initialize, Instr::JumpIfFalse(self.instructions.len()));
        self.emit_raw(call);
        // Retained super construction updates the existing selected TestCase
        // handle. The ordinary result is that same receiver, already rooted
        // in its frame slot. Only a successful call commits initialization.
        self.emit_raw(Instr::Pop);
        self.emit_raw(Instr::LoadBool(true));
        self.emit_raw(Instr::StoreVar(initialized));
        self.patch(done, Instr::Jump(self.instructions.len()));
    }

    fn compile_mir_body(&mut self, body: &MirBody) -> Result<(), CompileError> {
        let mut blocks = body.blocks.clone();
        blocks.sort_by_key(|block| block.id.0);

        let mut block_starts = HashMap::new();
        let back_edges = crate::compiler::exceptions::for_back_edges(body);
        let mut resume_starts = HashMap::new();
        let mut resume_jumps = std::collections::HashSet::new();
        let mut pending_jumps: Vec<(usize, BasicBlockId, bool)> = Vec::new();
        let mut pending_try_entries: Vec<(usize, usize, BasicBlockId, Option<usize>)> = Vec::new();
        let exception_scopes = crate::compiler::exceptions::ExceptionScopes::analyze(body);

        for (block_index, block) in blocks.iter().enumerate() {
            runmat_gc_api::safepoint_poll();
            self.pending_place_mutation = None;
            self.current_catch_scope = body
                .catch_scopes
                .get(&block.id)
                .and_then(|scopes| scopes.last().copied());
            let first_jump = pending_jumps.len();
            block_starts.insert(block.id, self.instructions.len());
            // Break and exception unwinding bypass the exhaustion path. Only
            // fresh entries reset the cursor. Both paths must still leave any
            // completed try scopes and run the header's resume bookkeeping.
            let loop_init = if matches!(block.terminator.kind, MirTerminatorKind::For { .. }) {
                let flag = self.alloc_temp();
                self.emit(Instr::LoadConst(0.0));
                self.emit(Instr::StoreVar(flag));
                resume_starts.insert(block.id, self.instructions.len());
                Some(flag)
            } else {
                None
            };
            for scope in exception_scopes.leaving_at(block.id) {
                self.emit(Instr::LeaveTry(*scope));
            }
            for (position, stmt) in block.statements.iter().enumerate() {
                self.record_resume_point(block.id, position)?;
                let next = block.statements.get(position + 1).map(|stmt| &stmt.kind);
                self.compile_mir_stmt(stmt, next)?;
            }
            self.record_resume_point(block.id, block.statements.len())?;
            match &block.terminator.kind {
                MirTerminatorKind::Goto(target) => {
                    let pc = self.emit(Instr::Jump(usize::MAX));
                    pending_jumps.push((pc, *target, false));
                }
                MirTerminatorKind::Branch {
                    cond,
                    then_block,
                    else_block,
                } => {
                    let false_pc = {
                        // The condition operand/test runs outside the ordinary
                        // statement PC range but has a compiler-owned span.
                        // The unconditional transfer below is synthetic.
                        let _span = SpanGuard::new(self, block.terminator.span);
                        self.compile_mir_operand(cond)?;
                        self.emit(Instr::JumpIfFalse(usize::MAX))
                    };
                    pending_jumps.push((false_pc, *else_block, true));
                    let true_pc = self.emit(Instr::Jump(usize::MAX));
                    pending_jumps.push((true_pc, *then_block, false));
                }
                MirTerminatorKind::Switch {
                    discr,
                    cases,
                    otherwise,
                } => {
                    // Errors raised by the switch value, a case value or a
                    // case test report the switch statement's location.
                    let _span = SpanGuard::new(self, block.terminator.span);
                    let discr_temp = self.alloc_temp();
                    self.compile_mir_operand(discr)?;
                    self.emit(Instr::StoreVar(discr_temp));
                    for (case, target) in cases {
                        self.emit(Instr::LoadVar(discr_temp));
                        self.compile_mir_operand(case)?;
                        // MATLAB case test: strcmp for text, == otherwise, any
                        // element of a cell case (one owner for every executor).
                        self.emit(Instr::CallBuiltinMulti(
                            runmat_runtime::builtins::introspection::switch_case_matches::SWITCH_CASE_MATCHES_BUILTIN_NAME
                                .to_string(),
                            2,
                            1,
                        ));
                        let next_case_pc = self.emit(Instr::JumpIfFalse(usize::MAX));
                        let target_pc = self.emit(Instr::Jump(usize::MAX));
                        pending_jumps.push((target_pc, *target, false));
                        self.patch(next_case_pc, Instr::JumpIfFalse(self.instructions.len()));
                    }
                    let otherwise_pc = self.emit(Instr::Jump(usize::MAX));
                    pending_jumps.push((otherwise_pc, *otherwise, false));
                }
                MirTerminatorKind::TryCatch {
                    try_block,
                    catch_block,
                    catch_binding,
                } => {
                    let catch_var = catch_binding
                        .map(|local| self.mir_local_slot(local))
                        .transpose()?;
                    let scope = block.id.0;
                    let enter_pc = self.emit(Instr::EnterTry {
                        scope,
                        catch_pc: usize::MAX,
                        catch_var,
                    });
                    pending_try_entries.push((enter_pc, scope, *catch_block, catch_var));
                    let try_pc = self.emit(Instr::Jump(usize::MAX));
                    pending_jumps.push((try_pc, *try_block, false));
                }
                MirTerminatorKind::For {
                    binding,
                    iterable,
                    body_block,
                    exit_block,
                    ..
                } => {
                    self.try_compile_mir_stochastic_evolution(
                        block.id,
                        *binding,
                        iterable,
                        *body_block,
                        *exit_block,
                        &mut pending_jumps,
                    )?;
                    self.compile_mir_for_terminator(
                        loop_init.expect("for header has an initialization flag"),
                        *binding,
                        iterable,
                        *body_block,
                        *exit_block,
                        &mut pending_jumps,
                    )?;
                }
                MirTerminatorKind::ParFor {
                    region,
                    iterable,
                    maximum_workers,
                    ..
                } => {
                    self.compile_mir_rvalue(iterable)?;
                    if let Some(maximum_workers) = maximum_workers {
                        self.compile_mir_rvalue(maximum_workers)?;
                    }
                    self.emit(Instr::ExecuteParfor {
                        region: *region,
                        has_maximum_workers: maximum_workers.is_some(),
                    });
                }
                MirTerminatorKind::Spmd { region, header, .. } => {
                    let header = match header.as_ref() {
                        runmat_mir::parallel::MirSpmdHeader::Default => {
                            crate::BytecodeSpmdHeader::Default
                        }
                        runmat_mir::parallel::MirSpmdHeader::One(value) => {
                            self.compile_mir_rvalue(value)?;
                            crate::BytecodeSpmdHeader::Exact
                        }
                        runmat_mir::parallel::MirSpmdHeader::Two(minimum, maximum) => {
                            self.compile_mir_rvalue(minimum)?;
                            self.compile_mir_rvalue(maximum)?;
                            crate::BytecodeSpmdHeader::Range
                        }
                        runmat_mir::parallel::MirSpmdHeader::Three(pool, minimum, maximum) => {
                            self.compile_mir_rvalue(pool)?;
                            self.compile_mir_rvalue(minimum)?;
                            self.compile_mir_rvalue(maximum)?;
                            crate::BytecodeSpmdHeader::PoolRange
                        }
                    };
                    self.emit(Instr::ExecuteSpmd {
                        region: *region,
                        header,
                    });
                }
                MirTerminatorKind::Return(values) => {
                    for scope in exception_scopes.active_at(block.id) {
                        self.emit(Instr::LeaveTry(scope));
                    }
                    {
                        let _span = SpanGuard::new(self, block.terminator.span);
                        self.ensure_frozen_initializer();
                    }
                    if values.is_empty() && block_index + 1 < blocks.len() {
                        self.emit(Instr::Return);
                    } else {
                        self.compile_mir_return(values)?;
                    }
                }
                MirTerminatorKind::Unreachable => {
                    for scope in exception_scopes.active_at(block.id) {
                        self.emit(Instr::LeaveTry(scope));
                    }
                    self.emit(Instr::Return);
                }
                MirTerminatorKind::Await {
                    future,
                    result,
                    resume,
                } => {
                    self.compile_mir_operand(future)?;
                    self.emit(Instr::Await);
                    if let Some(place) = result {
                        let tmp = self.alloc_temp();
                        self.emit(Instr::StoreVar(tmp));
                        self.compile_mir_assign_from_slot(place, tmp)?;
                    } else {
                        self.emit(Instr::Pop);
                    }
                    let resume_pc = self.emit(Instr::Jump(usize::MAX));
                    pending_jumps.push((resume_pc, *resume, false));
                }
            }
            for &(pc, target, _) in &pending_jumps[first_jump..] {
                if back_edges.contains(&(block.id, target)) {
                    resume_jumps.insert(pc);
                }
            }
        }

        for (pc, target, is_conditional) in pending_jumps {
            let starts = if resume_jumps.contains(&pc) {
                &resume_starts
            } else {
                &block_starts
            };
            let target_pc = *starts
                .get(&target)
                .ok_or_else(|| CompileError::new(format!("missing MIR target block {target:?}")))?;
            if is_conditional {
                self.patch(pc, Instr::JumpIfFalse(target_pc));
            } else {
                self.patch(pc, Instr::Jump(target_pc));
            }
        }

        for (pc, scope, target, catch_var) in pending_try_entries {
            let target_pc = *block_starts
                .get(&target)
                .ok_or_else(|| CompileError::new(format!("missing MIR catch block {target:?}")))?;
            self.patch(
                pc,
                Instr::EnterTry {
                    scope,
                    catch_pc: target_pc,
                    catch_var,
                },
            );
        }

        Ok(())
    }

    fn record_resume_point(
        &mut self,
        block: BasicBlockId,
        position: usize,
    ) -> Result<(), CompileError> {
        let function = self
            .function
            .ok_or_else(|| CompileError::new("compiler missing selected function"))?;
        let function = u32::try_from(function.0)
            .map(runmat_types::ProgramFunctionId)
            .map_err(|_| CompileError::new("function identity exceeds resume schema"))?;
        let position = u32::try_from(position)
            .map_err(|_| CompileError::new("MIR position exceeds resume schema"))?;
        let point = runmat_types::ProgramPointId {
            function,
            block: u32::try_from(block.0)
                .map_err(|_| CompileError::new("MIR block exceeds resume schema"))?,
            position,
        };
        let layout = self
            .layout
            .as_mut()
            .and_then(|layout| {
                layout
                    .functions
                    .get_mut(&runmat_hir::FunctionId(function.0 as usize))
            })
            .ok_or_else(|| CompileError::new("compiler missing function resume layout"))?;
        if layout
            .resume_points
            .insert(point, self.instructions.len())
            .is_some()
        {
            return Err(CompileError::new("duplicate MIR resume point"));
        }
        Ok(())
    }

    fn try_compile_mir_stochastic_evolution(
        &mut self,
        header_block: BasicBlockId,
        binding: runmat_mir::MirLocalId,
        iterable: &MirRvalue,
        body_block: BasicBlockId,
        exit_block: BasicBlockId,
        pending_jumps: &mut Vec<(usize, BasicBlockId, bool)>,
    ) -> Result<(), CompileError> {
        let Some(plan) = self.body.as_ref().and_then(|body| {
            stochastic_evolution::detect(body, header_block, binding, body_block, iterable)
        }) else {
            return Ok(());
        };
        let iteration_slot = self.mir_local_slot(plan.iteration_binding)?;
        let noise_slot = self.mir_local_slot(plan.noise)?;
        let state_slot = self.mir_local_slot(plan.state)?;
        // A selected attempt cannot execute LoadVar before the original For:
        // even a successful load may refresh an alias and clone shape metadata.
        let Some(steps) = self.stochastic_source_operand(&plan.steps)? else {
            return Ok(());
        };
        let Some(drift) = self.stochastic_source_operand(&plan.drift)? else {
            return Ok(());
        };
        let Some(scale) = self.stochastic_source_operand(&plan.scale)? else {
            return Ok(());
        };
        let Some(randn_args) = plan
            .randn_args
            .iter()
            .map(|arg| self.stochastic_source_operand(arg))
            .collect::<Result<Option<Vec<_>>, _>>()?
        else {
            return Ok(());
        };
        let selected = self.emit(Instr::StochasticEvolution {
            iteration_slot,
            noise_slot,
            state_slot,
            steps: steps.clone(),
            drift: drift.clone(),
            scale: scale.clone(),
            randn_args: randn_args.clone(),
            fallback_pc: usize::MAX,
        });
        let done = self.emit(Instr::Jump(usize::MAX));
        pending_jumps.push((done, exit_block, false));
        let fallback_pc = self.instructions.len();
        self.patch(
            selected,
            Instr::StochasticEvolution {
                iteration_slot,
                noise_slot,
                state_slot,
                steps,
                drift,
                scale,
                randn_args,
                fallback_pc,
            },
        );
        Ok(())
    }

    fn stochastic_source_operand(
        &self,
        operand: &MirOperand,
    ) -> Result<Option<StochasticSourceOperand>, CompileError> {
        Ok(Some(match operand {
            MirOperand::Local(local) => StochasticSourceOperand::Slot(self.mir_local_slot(*local)?),
            MirOperand::Constant(MirConstant::Number(source)) => {
                let Ok(value) = source.parse::<f64>() else {
                    return Ok(None);
                };
                StochasticSourceOperand::Number(value)
            }
            MirOperand::Constant(MirConstant::IntegerLiteral(source)) => {
                StochasticSourceOperand::Integer(runmat_value::IntValue::from(source))
            }
            MirOperand::Constant(MirConstant::Bool(value)) => StochasticSourceOperand::Bool(*value),
            MirOperand::Constant(MirConstant::String(value)) => {
                StochasticSourceOperand::String(value.0.clone())
            }
            // The normal For retains every other literal/handle's exact
            // evaluation and error timing.
            _ => return Ok(None),
        }))
    }

    fn compile_mir_for_terminator(
        &mut self,
        init_flag: usize,
        binding: runmat_mir::MirLocalId,
        iterable: &MirRvalue,
        body_block: BasicBlockId,
        exit_block: BasicBlockId,
        pending_jumps: &mut Vec<(usize, BasicBlockId, bool)>,
    ) -> Result<(), CompileError> {
        let MirRvalue::Range { start, step, end } = iterable else {
            return self.compile_mir_for_columns_terminator(
                init_flag,
                binding,
                iterable,
                body_block,
                exit_block,
                pending_jumps,
            );
        };
        let binding_slot = self.mir_local_slot(binding)?;
        let entered_flag = self.alloc_temp();
        // Keep the range cursor separate from the source binding: the latter
        // is published only for an iteration that will actually run, and a
        // body assignment to it does not alter the next range element.
        let cursor_var = self.alloc_temp();
        let end_var = self.alloc_temp();
        let step_var = self.alloc_temp();
        let count_var = self.alloc_temp();
        let index_var = self.alloc_temp();
        let slots = crate::bytecode::RangeLoopSlots {
            start: cursor_var,
            step: step_var,
            stop: end_var,
            count: count_var,
            index: index_var,
            binding: binding_slot,
            entered: entered_flag,
        };

        self.emit(Instr::LoadVar(init_flag));
        self.emit(Instr::LoadConst(0.0));
        self.emit(Instr::Equal);
        let already_initialized = self.emit(Instr::JumpIfFalse(usize::MAX));
        self.compile_mir_operand(start)?;
        self.emit(Instr::StoreVar(cursor_var));
        self.emit(Instr::LoadConst(0.0));
        self.emit(Instr::StoreVar(entered_flag));
        if let Some(step) = step {
            self.compile_mir_operand(step)?;
        } else {
            self.emit(Instr::LoadConst(1.0));
        }
        self.emit(Instr::StoreVar(step_var));
        self.compile_mir_operand(end)?;
        self.emit(Instr::StoreVar(end_var));
        self.emit(Instr::LoadConst(1.0));
        self.emit(Instr::StoreVar(init_flag));
        // Real double operands iterate colon's elements through the plan and
        // next instructions; any other operands take the cursor loop below.
        let plan_pc = self.emit(Instr::PlanRangeLoop {
            slots,
            generic_pc: usize::MAX,
        });
        let next_pc = self.instructions.len();
        self.patch(already_initialized, Instr::JumpIfFalse(next_pc));
        self.emit(Instr::NextRangeLoop {
            slots,
            generic_pc: usize::MAX,
            exit_pc: usize::MAX,
        });
        let planned_body_jump = self.emit(Instr::Jump(usize::MAX));
        pending_jumps.push((planned_body_jump, body_block, false));
        let increment_pc = self.instructions.len();
        self.emit(Instr::LoadVar(cursor_var));
        self.emit(Instr::LoadVar(step_var));
        self.emit(Instr::Add);
        self.emit(Instr::StoreVar(cursor_var));
        let condition_pc = self.instructions.len();
        self.patch(
            plan_pc,
            Instr::PlanRangeLoop {
                slots,
                generic_pc: condition_pc,
            },
        );

        self.emit(Instr::LoadVar(step_var));
        self.emit(Instr::LoadConst(0.0));
        self.emit(Instr::Equal);
        let nonzero_step = self.emit(Instr::JumpIfFalse(usize::MAX));
        let zero_step_exit = self.emit(Instr::Jump(usize::MAX));
        let after_zero_step = self.instructions.len();
        self.patch(nonzero_step, Instr::JumpIfFalse(after_zero_step));

        self.emit(Instr::LoadVar(step_var));
        self.emit(Instr::LoadConst(0.0));
        self.emit(Instr::GreaterEqual);
        let negative_step_branch = self.emit(Instr::JumpIfFalse(usize::MAX));
        self.emit(Instr::LoadVar(cursor_var));
        self.emit(Instr::LoadVar(end_var));
        self.emit(Instr::LessEqual);
        let positive_step_exit = self.emit(Instr::JumpIfFalse(usize::MAX));
        let condition_done = self.emit(Instr::Jump(usize::MAX));
        let negative_branch = self.instructions.len();
        self.patch(negative_step_branch, Instr::JumpIfFalse(negative_branch));
        self.emit(Instr::LoadVar(cursor_var));
        self.emit(Instr::LoadVar(end_var));
        self.emit(Instr::GreaterEqual);
        let negative_step_exit = self.emit(Instr::JumpIfFalse(usize::MAX));
        let body_jump_pc = self.instructions.len();
        self.patch(condition_done, Instr::Jump(body_jump_pc));

        self.emit(Instr::LoadVar(cursor_var));
        self.emit(Instr::StoreVar(binding_slot));
        self.emit(Instr::LoadConst(1.0));
        self.emit(Instr::StoreVar(entered_flag));
        let body_jump = self.emit(Instr::Jump(usize::MAX));
        pending_jumps.push((body_jump, body_block, false));

        let exit_pc = self.instructions.len();
        self.patch(
            next_pc,
            Instr::NextRangeLoop {
                slots,
                generic_pc: increment_pc,
                exit_pc,
            },
        );
        self.patch(zero_step_exit, Instr::Jump(exit_pc));
        self.patch(positive_step_exit, Instr::JumpIfFalse(exit_pc));
        self.patch(negative_step_exit, Instr::JumpIfFalse(exit_pc));
        self.emit(Instr::LoadVar(entered_flag));
        self.emit(Instr::LoadConst(0.0));
        self.emit(Instr::Equal);
        let nonempty_exit = self.emit(Instr::JumpIfFalse(usize::MAX));
        self.emit(Instr::CreateMatrix(0, 0));
        self.emit(Instr::StoreVar(binding_slot));
        self.patch(nonempty_exit, Instr::JumpIfFalse(self.instructions.len()));
        self.emit(Instr::LoadConst(0.0));
        self.emit(Instr::StoreVar(init_flag));
        let done = self.emit(Instr::Jump(usize::MAX));
        pending_jumps.push((done, exit_block, false));

        Ok(())
    }

    fn compile_mir_for_columns_terminator(
        &mut self,
        init_flag: usize,
        binding: runmat_mir::MirLocalId,
        iterable: &MirRvalue,
        body_block: BasicBlockId,
        exit_block: BasicBlockId,
        pending_jumps: &mut Vec<(usize, BasicBlockId, bool)>,
    ) -> Result<(), CompileError> {
        let binding_slot = self.mir_local_slot(binding)?;
        let iterable_slot = self.alloc_temp();
        let col_slot = self.alloc_temp();
        let col_count_slot = self.alloc_temp();

        self.emit(Instr::LoadVar(init_flag));
        self.emit(Instr::LoadConst(0.0));
        self.emit(Instr::Equal);
        let already_initialized = self.emit(Instr::JumpIfFalse(usize::MAX));

        self.compile_mir_rvalue(iterable)?;
        self.emit(Instr::StoreVar(iterable_slot));
        self.emit(Instr::LoadVar(iterable_slot));
        self.emit(Instr::LoadConst(2.0));
        self.emit(Instr::CallBuiltinMulti("size".to_string(), 2, 1));
        self.emit(Instr::StoreVar(col_count_slot));
        self.emit(Instr::LoadConst(1.0));
        self.emit(Instr::StoreVar(col_slot));
        self.emit(Instr::LoadConst(1.0));
        self.emit(Instr::StoreVar(init_flag));
        let after_update = self.emit(Instr::Jump(usize::MAX));

        let increment_pc = self.instructions.len();
        self.patch(already_initialized, Instr::JumpIfFalse(increment_pc));
        self.emit(Instr::LoadVar(col_slot));
        self.emit(Instr::LoadConst(1.0));
        self.emit(Instr::Add);
        self.emit(Instr::StoreVar(col_slot));

        let condition_pc = self.instructions.len();
        self.patch(after_update, Instr::Jump(condition_pc));
        self.emit(Instr::LoadVar(col_slot));
        self.emit(Instr::LoadVar(col_count_slot));
        self.emit(Instr::LessEqual);
        let exhausted = self.emit(Instr::JumpIfFalse(usize::MAX));

        self.emit(Instr::LoadVar(iterable_slot));
        self.emit(Instr::LoadVar(col_slot));
        self.emit(Instr::IndexSlice(2, 1, 1u32 << 0, 0));
        self.emit(Instr::StoreVar(binding_slot));
        let body_jump = self.emit(Instr::Jump(usize::MAX));
        pending_jumps.push((body_jump, body_block, false));

        let exit_pc = self.instructions.len();
        self.patch(exhausted, Instr::JumpIfFalse(exit_pc));
        self.emit(Instr::LoadConst(0.0));
        self.emit(Instr::StoreVar(init_flag));
        let done = self.emit(Instr::Jump(usize::MAX));
        pending_jumps.push((done, exit_block, false));

        Ok(())
    }

    fn take_assign_delete_flag(&mut self, place: &MirPlace) -> Result<bool, CompileError> {
        let Some(mutation) = self.pending_place_mutation.take() else {
            return Ok(false);
        };
        if !matches!(mutation.kind, runmat_hir::PlaceMutationKind::Delete) {
            return Ok(false);
        }
        if mutation.place != *place {
            return Err(self
                .compile_error(
                    "MIR delete assignment invariant violated: place mutation target must match assign target",
                )
                .with_identifier(IDENT_MIR_DELETE_ASSIGNMENT_PLACE_MISMATCH));
        }
        if mutation.creation_policy != runmat_hir::AssignmentCreationPolicy::ExistingOnly {
            return Err(self
                .compile_error(
                    "MIR delete assignment invariant violated: delete mutation requires ExistingOnly creation policy",
                )
                .with_identifier(IDENT_MIR_DELETE_ASSIGNMENT_CREATION_POLICY_INVALID));
        }
        Ok(true)
    }

    fn compile_mir_stmt(
        &mut self,
        stmt: &MirStmt,
        next: Option<&MirStmtKind>,
    ) -> Result<(), CompileError> {
        runmat_gc_api::safepoint_poll();
        // Short-circuit operands can emit nested temporary statements. They
        // share the outer statement's resume range and its source location.
        let _span_guard = self
            .current_span
            .is_none()
            .then(|| SpanGuard::new(self, stmt.span));
        if let (Some(frame), MirStmtKind::Expr(MirRvalue::Call(call))) =
            (&mut self.frozen_initializer, &stmt.kind)
        {
            if let MirCallee::SuperConstructor {
                current_class,
                super_class,
            } = &call.callee
            {
                if current_class != &frame.class
                    || super_class != &frame.parent
                    || !call.args.is_empty()
                    || frame.consumed_template
                {
                    return Err(self.compile_error(
                        "invalid selected frozen superclass initialization template",
                    ));
                }
                frame.consumed_template = true;
                return Ok(());
            }
        }
        match &stmt.kind {
            MirStmtKind::PrepareFixedAssignment(preparation) => {
                self.pending_place_mutation = None;
                self.compile_mir_fixed_assignment_target(preparation)
            }
            MirStmtKind::PreparedAssign { preparation, value } => {
                self.pending_place_mutation = None;
                if preparation.mutation.kind == runmat_types::PlaceMutationKind::Delete
                    && !self.mir_delete_rhs_is_empty_tensor_literal(value)
                {
                    return Err(self
                        .compile_error("prepared deletion requires an empty tensor literal RHS")
                        .with_identifier(IDENT_MIR_DELETE_ASSIGNMENT_RHS_INVALID));
                }
                self.compile_mir_rvalue(value)?;
                self.emit(Instr::CaptureScalarSequence);
                let root_slot = self.mir_place_root_slot(&preparation.mutation.place)?;
                self.emit(Instr::CommitFixedAssignment {
                    source_statement: preparation.source_statement,
                    root_slot,
                });
                Ok(())
            }
            MirStmtKind::Assign { place, value } => {
                let delete = self.take_assign_delete_flag(place)?;
                let masked_echo = matches!(value, MirRvalue::Call(call)
                    if call.local_script_secret == Some(runmat_mir::LocalScriptSecretUse::ReadWithMaskedEcho));
                if masked_echo
                    && (delete || !matches!(place, MirPlace::Local(_) | MirPlace::Binding(_)))
                {
                    return Err(self
                        .compile_error(
                            "getSecret automatic output requires a simple binding assignment",
                        )
                        .with_identifier("RunMat:getSecret:OutputUse"));
                }
                self.compile_mir_assign(place, value, delete)?;
                if masked_echo {
                    // StoreVar publishes the ordinary string first. The next
                    // instruction owns a fixed mask, never a read of the binding.
                    self.emit(Instr::EmitLocalScriptSecretMask);
                }
                Ok(())
            }
            MirStmtKind::Expr(value) => {
                self.pending_place_mutation = None;
                if matches!(next, Some(MirStmtKind::StatementOutput(output))
                    if matches!(output.source, runmat_mir::MirStatementOutputSource::AutomaticCall { .. }))
                {
                    return self.compile_automatic_statement_call(value);
                }
                self.compile_mir_rvalue(value)?;
                if value.has_statement_result()
                    && !matches!(next, Some(MirStmtKind::StatementOutput(output))
                        if matches!(output.source, runmat_mir::MirStatementOutputSource::Expression))
                {
                    self.emit(Instr::Pop);
                }
                Ok(())
            }
            MirStmtKind::StatementOutput(output) => {
                self.pending_place_mutation = None;
                match output.source {
                    runmat_mir::MirStatementOutputSource::Local(local) => {
                        self.emit(Instr::EmitVar {
                            var_index: self.mir_local_slot(local)?,
                            label: self.statement_output_label(&output.label)?,
                        });
                        Ok(())
                    }
                    runmat_mir::MirStatementOutputSource::Expression => {
                        self.emit(Instr::EmitStackTop {
                            label: self.statement_output_label(&output.label)?,
                        });
                        self.emit(Instr::Pop);
                        Ok(())
                    }
                    runmat_mir::MirStatementOutputSource::AutomaticCall { ans, display } => {
                        let ans_slot = self.mir_local_slot(ans)?;
                        self.emit(Instr::PublishAutomaticStatement { ans_slot, display });
                        Ok(())
                    }
                }
            }
            MirStmtKind::WorkspaceEffect { effect, bindings } => {
                self.pending_place_mutation = None;
                self.compile_mir_workspace_effect(effect, bindings)
            }
            MirStmtKind::EnvironmentEffect(_) => {
                self.pending_place_mutation = None;
                Ok(())
            }
            MirStmtKind::PlaceMutation(mutation) => {
                self.pending_place_mutation = Some(mutation.clone());
                Ok(())
            }
            MirStmtKind::MultiAssign { targets, value } => {
                self.pending_place_mutation = None;
                self.compile_mir_multi_assign(targets, value)
            }
            MirStmtKind::SequenceAssign { target, value } => {
                self.pending_place_mutation = None;
                self.compile_mir_sequence_assign(target, value)
            }
            MirStmtKind::CaptureSequence {
                destination,
                source,
            } => {
                self.pending_place_mutation = None;
                self.compile_mir_sequence_capture(destination.0, source)
            }
        }
    }

    fn compile_automatic_statement_call(&mut self, value: &MirRvalue) -> Result<(), CompileError> {
        if !value.may_have_automatic_statement_result() {
            return Err(self.compile_error("invalid automatic statement call"));
        }
        match value {
            MirRvalue::Member {
                base,
                member,
                sequence_use,
            } => self.compile_automatic_statement_subscript_chain(&runmat_mir::MirSubscriptChain {
                root: base.clone(),
                steps: vec![runmat_mir::MirSubscriptStep::Member(member.clone())],
                sequence_use: *sequence_use,
                context: runmat_types::ObjectIndexingContext::Statement,
            }),
            MirRvalue::SubscriptChain(chain) => {
                self.compile_automatic_statement_subscript_chain(chain)
            }
            MirRvalue::Call(call) => {
                // An executor intrinsic that takes the statement count
                // (`fetchOutputs(F);`) stages its own optional first output.
                if call
                    .executor_intrinsic()
                    .is_some_and(|intrinsic| intrinsic.takes_statement_nargout())
                {
                    if self.try_compile_parallel_call(call)? {
                        return Ok(());
                    }
                    return Err(self.compile_error("invalid automatic statement call"));
                }
                if call.authored_arguments.is_some() {
                    return Err(self.compile_error(
                        "authored free-call arguments do not select automatic statement dispatch",
                    ));
                }
                let MirCallee::Static(identity) = &call.callee else {
                    return Err(self.compile_error("automatic named statement lacks a static name"));
                };
                let (specs, _) = self.mir_call_arg_specs(&call.args)?;
                // A nested function called as a statement shares its parent's
                // variables exactly as the ordinary call does.
                let capture_slots = match identity {
                    CallableIdentity::BoundFunction(function) => {
                        let captures = self
                            .layout
                            .as_ref()
                            .and_then(|layout| layout.functions.get(function))
                            .map(|layout| layout.captures.clone())
                            .unwrap_or_default();
                        self.semantic_capture_slots_for_call(*function, &captures)?
                    }
                    _ => None,
                };
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                self.emit_call(
                    Instr::CallAutomaticStatement {
                        identity: identity.clone(),
                        fallback_policy: call.fallback_policy,
                        workspace_name: call
                            .workspace_first_name
                            .as_ref()
                            .map(|name| name.0.clone()),
                        specs,
                        requested_outputs: call.requested_outputs.known_count().unwrap_or(1),
                        capture_slots,
                    },
                    call,
                );
                Ok(())
            }
            _ => Err(self.compile_error("invalid automatic statement call")),
        }
    }

    fn statement_output_label(
        &self,
        label: &runmat_mir::MirStatementOutputLabel,
    ) -> Result<crate::bytecode::EmitLabel, CompileError> {
        Ok(match label {
            runmat_mir::MirStatementOutputLabel::Ans => crate::bytecode::EmitLabel::Ans,
            runmat_mir::MirStatementOutputLabel::Binding(binding) => {
                crate::bytecode::EmitLabel::Var(self.binding_slot(*binding)?)
            }
        })
    }

    fn compile_mir_sequence_capture(
        &mut self,
        sequence_slot: usize,
        source: &runmat_mir::MirExpansionSource,
    ) -> Result<(), CompileError> {
        match source {
            runmat_mir::MirExpansionSource::SubscriptChain(chain) => {
                self.compile_subscript_chain(chain, Some(sequence_slot))?;
            }
            runmat_mir::MirExpansionSource::Member { base, member } => {
                self.compile_mir_operand(base)?;
                self.emit(Instr::CaptureMemberSequence {
                    member: member.clone(),
                    sequence_slot,
                });
            }
            runmat_mir::MirExpansionSource::DynamicMember { base, member } => {
                self.compile_mir_operand(base)?;
                self.compile_mir_operand(member)?;
                self.emit(Instr::CaptureMemberDynamicSequence { sequence_slot });
            }
            runmat_mir::MirExpansionSource::CellContents { base, indexing } => {
                self.compile_mir_operand(base)?;
                let (index_count, expand_all) =
                    self.compile_mir_cell_selector_operands(indexing)?;
                self.emit(Instr::CaptureCellContentsSequence {
                    sequence_slot,
                    num_indices: if expand_all { 0 } else { index_count },
                    expand_all,
                });
            }
            runmat_mir::MirExpansionSource::ReturnedOutputs(base) => {
                self.compile_mir_operand(base)?;
                self.emit(Instr::CaptureReturnedOutputsSequence { sequence_slot });
            }
        }
        Ok(())
    }

    fn compile_mir_sequence_assign(
        &mut self,
        target: &runmat_mir::MirSequenceTarget,
        value: &MirRvalue,
    ) -> Result<(), CompileError> {
        let (base, dynamic_member) = match target {
            runmat_mir::MirSequenceTarget::Member { base, .. } => (base, None),
            runmat_mir::MirSequenceTarget::DynamicMember { base, member } => (base, Some(member)),
            runmat_mir::MirSequenceTarget::CellContents { .. } => {
                return Err(self.compile_error(
                    "legacy sequence-assignment statements cannot target brace contents",
                ));
            }
        };
        self.compile_mir_place_read(base)?;
        self.emit(Instr::MemberSequenceCardinality);
        let count_slot = self.alloc_temp();
        self.emit(Instr::StoreVar(count_slot));

        // Materialize the already-evaluated destination before producing the
        // transient value sequence. The sequence register is deliberately a
        // single-instruction channel: its producer must be followed
        // immediately by the member-sequence store that consumes it.
        self.compile_mir_member_base_for_assignment(base, false)?;
        if let Some(member) = dynamic_member {
            self.compile_mir_operand(member)?;
        }

        let sequence_capture = match value {
            MirRvalue::Member { base, member, .. } => {
                self.compile_mir_operand(base)?;
                self.emit(Instr::LoadMemberSequenceUsingOutputSlot {
                    member: member.clone(),
                    output_count_slot: count_slot,
                });
                None
            }
            MirRvalue::DynamicMember { base, member, .. } => {
                self.compile_mir_operand(base)?;
                self.compile_mir_operand(member)?;
                self.emit(Instr::LoadMemberDynamicSequenceUsingOutputSlot {
                    output_count_slot: count_slot,
                });
                None
            }
            MirRvalue::Call(call) => {
                if call.requested_outputs != RequestedOutputCount::DestinationSequenceCardinality {
                    return Err(self.compile_error(
                        "sequence assignment call is missing its destination-cardinality request",
                    ));
                }
                self.compile_mir_call_with_output_count(
                    call,
                    ResolvedCallOutputCount::FromSlot(count_slot),
                )?;
                Some(Instr::CaptureCallOutputSequence)
            }
            _ => {
                self.compile_mir_rvalue(value)?;
                Some(Instr::CaptureScalarSequence)
            }
        };
        if let Some(capture) = sequence_capture {
            self.emit(capture);
        }

        if dynamic_member.is_some() {
            self.emit(Instr::StoreMemberDynamicSequence);
        } else if let runmat_mir::MirSequenceTarget::Member { member, .. } = target {
            self.emit(Instr::StoreMemberSequence(member.clone()));
        }
        self.emit_store_back_mir_member_chain(base, false)
    }

    fn compile_mir_workspace_effect(
        &mut self,
        effect: &runmat_hir::WorkspaceEffect,
        bindings: &[runmat_mir::MirLocalId],
    ) -> Result<(), CompileError> {
        let (ids, names) = self.mir_workspace_effect_names(bindings)?;
        match effect {
            runmat_hir::WorkspaceEffect::MutatesGlobal => {
                self.emit(Instr::DeclareGlobalNamed(ids, names));
            }
            runmat_hir::WorkspaceEffect::MutatesPersistent => {
                self.emit(Instr::DeclarePersistentNamed(ids, names));
            }
            _ => {}
        }
        Ok(())
    }

    fn mir_workspace_effect_names(
        &self,
        bindings: &[runmat_mir::MirLocalId],
    ) -> Result<(Vec<usize>, Vec<String>), CompileError> {
        let layout = self
            .layout
            .as_ref()
            .ok_or_else(|| CompileError::new("compiler missing VM layout"))?;
        let function = self
            .function
            .ok_or_else(|| CompileError::new("compiler missing selected function"))?;
        let function_layout = layout.functions.get(&function).ok_or_else(|| {
            CompileError::new(format!("missing VM layout for function {function:?}"))
        })?;
        let mut ids = Vec::with_capacity(bindings.len());
        let mut names = Vec::with_capacity(bindings.len());
        for binding in bindings {
            let slot = function_layout
                .mir_local_slots
                .get(binding)
                .ok_or_else(|| {
                    CompileError::new(format!("missing VM slot for MIR local {binding:?}"))
                })?;
            let binding_id = function_layout
                .binding_slots
                .iter()
                .find_map(|(binding_id, binding_slot)| {
                    (*binding_slot == *slot).then_some(*binding_id)
                })
                .ok_or_else(|| {
                    CompileError::new(format!("missing binding for VM slot {:?}", slot))
                })?;
            let name = layout
                .storage_bindings
                .get(&binding_id)
                .map(|binding| binding.name.clone())
                .ok_or_else(|| {
                    CompileError::new(format!("missing binding name for {binding_id:?}"))
                })?;
            ids.push(slot.0);
            names.push(name);
        }
        Ok((ids, names))
    }

    fn compile_mir_multi_assign(
        &mut self,
        targets: &runmat_mir::MirOutputTargetList,
        value: &MirRvalue,
    ) -> Result<(), CompileError> {
        if targets
            .targets
            .iter()
            .any(|target| matches!(target, MirOutputTarget::Sequence(_)))
        {
            return self.compile_mir_dynamic_multi_assign(targets, value);
        }
        let output_count = self.output_count_for_targets(targets)?;
        let parallel_output_count = match value {
            MirRvalue::Distributed(runmat_mir::parallel::MirDistributedOp::GlobalIndices {
                requested_outputs,
                ..
            })
            | MirRvalue::Collective(runmat_mir::parallel::MirCollectiveOp::Receive {
                requested_outputs,
                ..
            }) => Some(usize::from(*requested_outputs)),
            _ => None,
        };
        if parallel_output_count.is_some_and(|count| count != output_count) {
            return Err(self.compile_error(
                "parallel operation output count disagrees with its assignment targets",
            ));
        }
        match value {
            MirRvalue::Call(call) => self.compile_mir_call_for_multi_assign(call, output_count)?,
            MirRvalue::Index { base, indexing }
                if indexing.kind == IndexKind::Brace
                    && matches!(indexing.result_context, IndexResultContext::ReadCommaList) =>
            {
                if output_count == 1 {
                    // Select one value without changing an indexing operation into
                    // argument expansion. Preserve object subsref and selector errors.
                    self.compile_subscript_chain(
                        &runmat_mir::MirSubscriptChain {
                            root: base.clone(),
                            steps: vec![runmat_mir::MirSubscriptStep::Index(indexing.clone())],
                            sequence_use: runmat_types::SequenceUse::SelectPrefix { count: 1 },
                            context: runmat_types::ObjectIndexingContext::Expression,
                        },
                        None,
                    )?;
                } else {
                    self.compile_mir_cell_expand_for_multi_assign(base, indexing, output_count)?;
                }
            }
            _ => self.compile_mir_rvalue(value)?,
        }
        let emits_requested_values = matches!(value, MirRvalue::Call(_))
            || matches!(
                value,
                MirRvalue::Index { indexing, .. }
                    if indexing.kind == IndexKind::Brace
                        && matches!(indexing.result_context, IndexResultContext::ReadCommaList)
            )
            || matches!(
                value,
                MirRvalue::Member {
                    sequence_use: runmat_types::SequenceUse::SelectPrefix { count },
                    ..
                } | MirRvalue::DynamicMember {
                    sequence_use: runmat_types::SequenceUse::SelectPrefix { count },
                    ..
                } if *count == output_count
            )
            || matches!(
                value,
                MirRvalue::SubscriptChain(chain)
                    if matches!(chain.sequence_use, runmat_types::SequenceUse::SelectPrefix { count } if count == output_count)
            )
            // These typed instructions already publish one stack slot per
            // requested output; Unpack would consume the last scalar instead.
            || parallel_output_count.is_some();
        if !emits_requested_values {
            self.emit(Instr::Unpack(targets.targets.len()));
            if output_count > 1 {
                // Scalar Unpack is an unconditional TooManyOutputs error.
                // It has no normal successor and cannot initialize targets.
                return Ok(());
            }
        }
        self.store_fixed_outputs(targets.targets.iter())
    }

    fn store_fixed_outputs<'a>(
        &mut self,
        mut targets: impl DoubleEndedIterator<Item = &'a MirOutputTarget> + Clone,
    ) -> Result<(), CompileError> {
        // Results arrive with the last output on top. A later selector can
        // read an earlier destination, and repeated destinations must keep
        // the last write. Independent slot stores need no staging.
        let mut slots = std::collections::HashSet::new();
        let mut independent = true;
        for target in targets.clone() {
            match target {
                MirOutputTarget::Discard => continue,
                MirOutputTarget::Place(place @ (MirPlace::Local(_) | MirPlace::Binding(_)))
                    if slots.insert(self.mir_place_slot(place)?) =>
                {
                    continue
                }
                _ => {
                    independent = false;
                    break;
                }
            }
        }
        if independent {
            for target in targets.rev() {
                self.compile_mir_output_target_store(target)?;
            }
            return Ok(());
        }

        let Some(first) = targets.next() else {
            return Ok(());
        };
        let Some(second) = targets.next() else {
            return self.compile_mir_output_target_store(first);
        };
        let mut staged = Vec::new();
        for target in targets.rev() {
            if matches!(target, MirOutputTarget::Discard) {
                self.emit(Instr::Pop);
            } else {
                let slot = self.alloc_temp();
                self.emit(Instr::StoreVar(slot));
                staged.push((target, slot));
            }
        }
        self.emit(Instr::Swap);
        self.compile_mir_output_target_store(first)?;
        self.compile_mir_output_target_store(second)?;
        for (target, slot) in staged.into_iter().rev() {
            self.emit(Instr::LoadVar(slot));
            self.compile_mir_output_target_store(target)?;
        }
        Ok(())
    }

    fn compile_mir_dynamic_multi_assign(
        &mut self,
        targets: &runmat_mir::MirOutputTargetList,
        value: &MirRvalue,
    ) -> Result<(), CompileError> {
        if targets.requested_outputs != RequestedOutputCount::DestinationSequenceCardinality {
            return Err(self.compile_error(
                "runtime-cardinality output targets require destination-cardinality output selection",
            ));
        }
        self.emit(Instr::BeginOutputAssignment {
            target_count: targets.targets.len(),
        });
        for target in &targets.targets {
            match target {
                MirOutputTarget::Place(_) => {
                    self.emit(Instr::PrepareFixedOutputTarget);
                }
                MirOutputTarget::Discard => {
                    self.emit(Instr::PrepareDiscardOutputTarget);
                }
                MirOutputTarget::Sequence(target) => {
                    self.compile_mir_sequence_output_target(target)?;
                }
            }
        }
        self.emit(Instr::LoadPreparedOutputCardinality);
        let count_slot = self.alloc_temp();
        self.emit(Instr::StoreVar(count_slot));

        match value {
            MirRvalue::Member { base, member, .. } => {
                self.compile_mir_operand(base)?;
                self.emit(Instr::LoadMemberSequenceUsingOutputSlot {
                    member: member.clone(),
                    output_count_slot: count_slot,
                });
            }
            MirRvalue::DynamicMember { base, member, .. } => {
                self.compile_mir_operand(base)?;
                self.compile_mir_operand(member)?;
                self.emit(Instr::LoadMemberDynamicSequenceUsingOutputSlot {
                    output_count_slot: count_slot,
                });
            }
            MirRvalue::Index { base, indexing }
                if indexing.kind == IndexKind::Brace
                    && indexing.result_context == IndexResultContext::ReadCommaList =>
            {
                self.compile_mir_cell_list(base, indexing)?;
            }
            MirRvalue::SubscriptChain(chain) => {
                self.compile_subscript_chain_to_register(chain)?;
            }
            MirRvalue::Call(call) => {
                if call.requested_outputs != RequestedOutputCount::DestinationSequenceCardinality {
                    return Err(self.compile_error(
                        "dynamic output assignment call is missing its destination-cardinality request",
                    ));
                }
                self.compile_mir_call_with_output_count(
                    call,
                    ResolvedCallOutputCount::FromSlot(count_slot),
                )?;
                self.emit(Instr::CaptureCallOutputSequence);
            }
            _ => {
                self.compile_mir_rvalue(value)?;
                self.emit(Instr::CaptureScalarSequence);
            }
        }

        let fixed = targets
            .targets
            .iter()
            .filter(|t| !matches!(t, MirOutputTarget::Sequence(_)));
        self.emit(Instr::CommitPreparedOutputTargets {
            retained_outputs: fixed.clone().count(),
        });
        self.store_fixed_outputs(fixed)
    }

    fn compile_mir_sequence_output_target(
        &mut self,
        target: &runmat_mir::MirSequenceTarget,
    ) -> Result<(), CompileError> {
        let root_slot = self.mir_place_root_slot(target.base())?;
        self.emit(Instr::BeginSequenceOutputTarget {
            root_slot,
            root_creation: target.root_creation(),
        });
        self.compile_mir_sequence_target_path(target.base())?;
        match target {
            runmat_mir::MirSequenceTarget::Member { member, .. } => {
                self.emit(Instr::FinishMemberSequenceOutputTarget(member.clone()));
            }
            runmat_mir::MirSequenceTarget::DynamicMember { member, .. } => {
                self.compile_mir_operand(member)?;
                self.emit(Instr::FinishDynamicMemberSequenceOutputTarget);
            }
            runmat_mir::MirSequenceTarget::CellContents { indexing, .. } => {
                let (component_count, selectors) =
                    self.compile_prepared_index_components(indexing)?;
                self.emit(Instr::FinishCellContentsSequenceOutputTarget {
                    component_count,
                    selectors,
                    expand_all: indexing.cell_expand_all,
                });
            }
        }
        Ok(())
    }

    fn compile_mir_sequence_target_path(&mut self, place: &MirPlace) -> Result<(), CompileError> {
        match place {
            MirPlace::Local(_) | MirPlace::Binding(_) => Ok(()),
            MirPlace::Member(base, member) => {
                self.compile_mir_sequence_target_path(base)?;
                self.emit(Instr::PrepareMemberPathStep {
                    member: member.clone(),
                    child_creation: runmat_types::AssignmentChildCreation::ExistingOnly,
                });
                Ok(())
            }
            MirPlace::DynamicMember(base, member) => {
                self.compile_mir_sequence_target_path(base)?;
                self.compile_mir_operand(member)?;
                self.emit(Instr::PrepareDynamicMemberPathStep {
                    child_creation: runmat_types::AssignmentChildCreation::ExistingOnly,
                });
                Ok(())
            }
            MirPlace::Index(base, indexing) => {
                self.compile_mir_sequence_target_path(base)?;
                let (component_count, selectors) =
                    self.compile_prepared_index_components(indexing)?;
                match indexing.kind {
                    IndexKind::Paren => self.emit(Instr::PrepareParenthesesPathStep {
                        child_creation: runmat_types::AssignmentChildCreation::ExistingOnly,
                        component_count,
                        selectors,
                    }),
                    IndexKind::Brace => self.emit(Instr::PrepareBracesPathStep {
                        child_creation: runmat_types::AssignmentChildCreation::ExistingOnly,
                        component_count,
                        selectors,
                        expand_all: indexing.cell_expand_all,
                    }),
                };
                Ok(())
            }
        }
    }

    fn mir_place_root_slot(&self, place: &MirPlace) -> Result<usize, CompileError> {
        match place {
            MirPlace::Local(_) | MirPlace::Binding(_) => self.mir_place_slot(place),
            MirPlace::Member(base, _)
            | MirPlace::DynamicMember(base, _)
            | MirPlace::Index(base, _) => self.mir_place_root_slot(base),
        }
    }

    fn compile_prepared_index_components(
        &mut self,
        indexing: &MirIndexing,
    ) -> Result<(usize, Vec<crate::bytecode::BytecodeSubscriptSelector>), CompileError> {
        indexing.validate_target_selectors().map_err(|error| {
            self.compile_error(format!("invalid MIR target selectors: {error}"))
        })?;
        let component_count = if indexing.cell_expand_all {
            0
        } else {
            indexing.components.len()
        };
        self.emit(Instr::BeginPreparedIndexSelectors { component_count });
        if indexing.cell_expand_all {
            return Ok((0, Vec::new()));
        }
        let mut selectors = Vec::with_capacity(indexing.components.len());
        for (component_index, component) in indexing.components.iter().enumerate() {
            match component {
                MirIndexComponent::Colon => {
                    selectors.push(crate::bytecode::BytecodeSubscriptSelector::Colon)
                }
                MirIndexComponent::Expr(operand) => {
                    self.compile_mir_operand(operand)?;
                    selectors.push(crate::bytecode::BytecodeSubscriptSelector::Value);
                }
                MirIndexComponent::PreparedExpr(region) => {
                    self.compile_mir_prepared_expression_region(region)?;
                    selectors.push(crate::bytecode::BytecodeSubscriptSelector::Value);
                }
                MirIndexComponent::ContextualExpr(region) => {
                    let previous = self.index_end_context.replace(IndexEndContext::Prepared {
                        component: component_index,
                        preceding: 0,
                        expansion_slots: Vec::new(),
                    });
                    let result = self.compile_mir_expression_region(region);
                    self.index_end_context = previous;
                    result?;
                    selectors.push(crate::bytecode::BytecodeSubscriptSelector::Value);
                }
                MirIndexComponent::Expansion(region) => {
                    self.compile_mir_expression_steps(&region.steps)?;
                    self.compile_mir_call_arg(&region.argument)?;
                    let (mut specs, _) =
                        self.mir_call_arg_specs(std::slice::from_ref(&region.argument))?;
                    selectors.push(crate::bytecode::BytecodeSubscriptSelector::Expansion(
                        specs.remove(0),
                    ));
                }
            }
        }
        Ok((component_count, selectors))
    }

    fn compile_mir_expression_region(
        &mut self,
        region: &runmat_mir::MirExpressionRegion,
    ) -> Result<(), CompileError> {
        region
            .validate()
            .map_err(|message| self.compile_error(message))?;
        self.compile_mir_expression_steps(region.steps())?;
        self.compile_mir_operand(region.result())
    }

    fn compile_mir_prepared_expression_region(
        &mut self,
        region: &runmat_mir::MirPreparedExpressionRegion,
    ) -> Result<(), CompileError> {
        region
            .validate()
            .map_err(|message| self.compile_error(message))?;
        self.compile_mir_expression_steps(region.steps())?;
        self.compile_mir_operand(region.result())
    }

    fn compile_mir_expression_steps(
        &mut self,
        steps: &[runmat_mir::MirExpressionStep],
    ) -> Result<(), CompileError> {
        for step in steps {
            let statement = match step {
                runmat_mir::MirExpressionStep::Let { local, value, span } => MirStmt {
                    kind: MirStmtKind::Assign {
                        place: MirPlace::Local(*local),
                        value: value.clone(),
                    },
                    span: *span,
                },
                runmat_mir::MirExpressionStep::CaptureSequence {
                    destination,
                    source,
                    span,
                } => MirStmt {
                    kind: MirStmtKind::CaptureSequence {
                        destination: *destination,
                        source: source.clone(),
                    },
                    span: *span,
                },
            };
            self.compile_mir_stmt(&statement, None)?;
        }
        Ok(())
    }

    fn compile_contextual_slice_components(
        &mut self,
        indexing: &MirIndexing,
    ) -> Result<(usize, u32, u32), CompileError> {
        self.emit(Instr::BeginContextualIndexSelectors {
            component_count: indexing.components.len(),
        });
        let mut numeric_count = 0usize;
        let mut colon_mask = 0u32;
        let end_mask = 0u32;
        for (component_index, component) in indexing.components.iter().enumerate() {
            match component {
                MirIndexComponent::Colon => self.set_selector_mask_bit(
                    &mut colon_mask,
                    component_index,
                    IDENT_MIR_SLICE_INDEX_PLAN_INVALID,
                    "contextual selector dimension exceeds mask width",
                )?,
                MirIndexComponent::Expr(operand) => {
                    self.compile_mir_operand(operand)?;
                    numeric_count += 1;
                }
                MirIndexComponent::PreparedExpr(region) => {
                    self.compile_mir_prepared_expression_region(region)?;
                    numeric_count += 1;
                }
                MirIndexComponent::ContextualExpr(region) => {
                    let previous = self
                        .index_end_context
                        .replace(IndexEndContext::Contextual(component_index));
                    let result = self.compile_mir_expression_region(region);
                    self.index_end_context = previous;
                    result?;
                    numeric_count += 1;
                }
                MirIndexComponent::Expansion(_) => {
                    return Err(self.compile_error(
                        "expanding selectors require ordered subscript-path lowering",
                    ));
                }
            }
        }
        self.emit(Instr::FinishContextualIndexSelectors {
            component_count: indexing.components.len(),
        });
        Ok((numeric_count, colon_mask, end_mask))
    }

    fn compile_contextual_index_values(
        &mut self,
        indexing: &MirIndexing,
    ) -> Result<(), CompileError> {
        self.emit(Instr::BeginContextualIndexSelectors {
            component_count: indexing.components.len(),
        });
        for (component_index, component) in indexing.components.iter().enumerate() {
            match component {
                MirIndexComponent::Colon => {
                    self.emit(Instr::LoadString(":".into()));
                }
                MirIndexComponent::Expr(operand) => {
                    self.compile_mir_operand(operand)?;
                }
                MirIndexComponent::PreparedExpr(region) => {
                    self.compile_mir_prepared_expression_region(region)?;
                }
                MirIndexComponent::ContextualExpr(region) => {
                    let previous = self
                        .index_end_context
                        .replace(IndexEndContext::Contextual(component_index));
                    let result = self.compile_mir_expression_region(region);
                    self.index_end_context = previous;
                    result?;
                }
                MirIndexComponent::Expansion(_) => {
                    return Err(self.compile_error(
                        "expanding selectors require ordered subscript-path lowering",
                    ));
                }
            }
        }
        self.emit(Instr::FinishContextualIndexSelectors {
            component_count: indexing.components.len(),
        });
        Ok(())
    }

    fn compile_mir_output_target_store(
        &mut self,
        target: &MirOutputTarget,
    ) -> Result<(), CompileError> {
        match target {
            MirOutputTarget::Place(place @ (MirPlace::Local(_) | MirPlace::Binding(_))) => {
                let slot = self.mir_place_slot(place)?;
                self.emit(Instr::StoreVar(slot));
                Ok(())
            }
            MirOutputTarget::Place(place) => {
                if let MirPlace::Index(_, indexing) = place {
                    if indexing.result_context != IndexResultContext::AssignmentTarget {
                        return Err(self
                            .compile_error(
                                "MIR multi-assign output target index lowering expected AssignmentTarget context",
                            )
                            .with_identifier(IDENT_MIR_INDEX_CONTEXT_INVALID));
                    }
                }
                let tmp = self.alloc_temp();
                self.emit(Instr::StoreVar(tmp));
                self.compile_mir_assign_from_slot(place, tmp)
            }
            MirOutputTarget::Sequence(_) => Err(self.compile_error(
                "runtime-cardinality output targets require prepared multi-assignment lowering",
            )),
            MirOutputTarget::Discard => {
                self.emit(Instr::Pop);
                Ok(())
            }
        }
    }

    fn compile_mir_assign_from_slot(
        &mut self,
        place: &MirPlace,
        value_slot: usize,
    ) -> Result<(), CompileError> {
        match place {
            MirPlace::Local(_) | MirPlace::Binding(_) => {
                self.emit(Instr::LoadVar(value_slot));
                let slot = self.mir_place_slot(place)?;
                self.emit(Instr::StoreVar(slot));
                Ok(())
            }
            MirPlace::Index(base, indexing) => {
                if let Ok(base_slot) = self.mir_place_slot(base) {
                    self.emit(match place.first_root_step() {
                        Some(runmat_mir::MirRootStep::Index(IndexKind::Brace)) => {
                            Instr::LoadVarForCellAssignment(base_slot)
                        }
                        _ => Instr::LoadVarForIndexAssignment(base_slot),
                    });
                    self.compile_mir_store_indexed_value_from_temp(
                        indexing, value_slot, false, false,
                    )?;
                    self.emit(Instr::StoreVar(base_slot));
                    return Ok(());
                }
                self.compile_mir_place_read(base)?;
                self.compile_mir_store_indexed_value_from_temp(indexing, value_slot, false, false)?;
                self.emit_store_back_mir_member_chain(base, false)
            }
            MirPlace::Member(base, member) => {
                self.compile_mir_member_base_for_assignment(base, false)?;
                self.emit(Instr::LoadVar(value_slot));
                self.emit(Instr::StoreMemberOrInit(member.clone()));
                self.emit_store_back_mir_member_chain(base, false)
            }
            MirPlace::DynamicMember(base, member) => {
                self.compile_mir_member_base_for_assignment(base, false)?;
                self.compile_mir_operand(member)?;
                self.emit(Instr::LoadVar(value_slot));
                self.emit(Instr::StoreMemberDynamicOrInit);
                self.emit_store_back_mir_member_chain(base, false)
            }
        }
    }

    fn compile_mir_cell_expand_for_multi_assign(
        &mut self,
        base: &MirOperand,
        indexing: &MirIndexing,
        output_count: usize,
    ) -> Result<(), CompileError> {
        self.compile_mir_operand(base)?;
        let (index_count, expand_all) = self.compile_mir_cell_selector_operands(indexing)?;
        if expand_all {
            self.emit(Instr::IndexCellExpand {
                num_indices: 0,
                out_count: output_count,
            });
        } else {
            self.emit(Instr::IndexCellExpand {
                num_indices: index_count,
                out_count: output_count,
            });
        }
        Ok(())
    }

    fn compile_mir_cell_list(
        &mut self,
        base: &MirOperand,
        indexing: &MirIndexing,
    ) -> Result<(), CompileError> {
        self.compile_mir_operand(base)?;
        let (index_count, expand_all) = self.compile_mir_cell_selector_operands(indexing)?;
        self.emit(Instr::IndexCellList {
            num_indices: if expand_all { 0 } else { index_count },
        });
        Ok(())
    }

    fn compile_mir_cell_selector_operands(
        &mut self,
        indexing: &MirIndexing,
    ) -> Result<MirCellSelectorCompileResult, CompileError> {
        if indexing
            .components
            .iter()
            .any(|component| matches!(component, MirIndexComponent::ContextualExpr(_)))
        {
            self.compile_contextual_index_values(indexing)?;
            return Ok((indexing.components.len(), false));
        }
        let expand_all = indexing.cell_expand_all;
        let mut index_count = 0usize;
        for component in &indexing.components {
            match component {
                MirIndexComponent::Colon => {
                    if !expand_all {
                        self.emit(Instr::LoadString(":".to_string()));
                        index_count += 1;
                    }
                }
                MirIndexComponent::Expr(operand) => {
                    self.compile_mir_operand(operand)?;
                    index_count += 1;
                }
                MirIndexComponent::PreparedExpr(region) => {
                    self.compile_mir_prepared_expression_region(region)?;
                    index_count += 1;
                }
                MirIndexComponent::ContextualExpr(_) => {
                    return Err(self.compile_error(
                        "contextual brace selectors require prepared indexing lowering",
                    ));
                }
                MirIndexComponent::Expansion(_) => {
                    return Err(self.compile_error(
                        "expanding selectors require ordered subscript-path lowering",
                    ));
                }
            }
        }
        if expand_all
            && indexing
                .components
                .iter()
                .any(|component| !matches!(component, MirIndexComponent::Colon))
        {
            return Err(
                self.compile_error(
                    "MIR cell expansion invariant violated: expand_all requires all-colon selectors",
                )
                .with_identifier(IDENT_MIR_CELL_EXPAND_PLAN_INVALID),
            );
        }
        Ok((index_count, expand_all))
    }

    fn compile_mir_call_for_multi_assign(
        &mut self,
        call: &MirCall,
        output_count: usize,
    ) -> Result<(), CompileError> {
        match call.requested_outputs {
            RequestedOutputCount::Zero if output_count == 0 => {}
            RequestedOutputCount::One if output_count == 1 => {}
            RequestedOutputCount::Exactly(count) if count == output_count => {}
            _ => {
                return Err(self
                    .compile_error("MIR multi-assign call output count does not match targets")
                    .with_identifier(IDENT_MIR_MULTI_ASSIGN_OUTPUT_COUNT_MISMATCH));
            }
        }
        if call.authored_arguments.is_some() {
            return self
                .compile_authored_free_call(call, ResolvedCallOutputCount::Fixed(output_count));
        }
        if self.try_compile_parallel_call(call)? {
            // An executor intrinsic pushes its handle even when the statement
            // requests no output (`batch(...);`). Discard it so every
            // control-flow join sees the requested stack depth.
            let pushes = self
                .instructions
                .last()
                .and_then(Instr::stack_effect)
                .map_or(0, |effect| effect.pushes);
            for _ in output_count..pushes {
                self.emit(Instr::Pop);
            }
            return Ok(());
        }
        let (specs, has_expansion) = self.mir_call_arg_specs(&call.args)?;
        if matches!(call.syntax, CallSyntax::Method | CallSyntax::DottedInvoke) {
            match &call.callee {
                MirCallee::Static(
                    CallableIdentity::BoundFunction(_) | CallableIdentity::ExternalFunction { .. },
                ) => {}
                MirCallee::SuperMethod { .. } => {}
                MirCallee::SuperConstructor { .. } => {
                    return Err(self
                        .compile_error("MIR method-call lowering found super-constructor callee")
                        .with_identifier(IDENT_MIR_METHOD_CALL_CALLEE_INVALID));
                }
                MirCallee::Dynamic(_) => {
                    return Err(self
                        .compile_error(
                            "MIR method-call lowering expected a non-semantic static callee",
                        )
                        .with_identifier(IDENT_MIR_METHOD_CALL_CALLEE_INVALID));
                }
                MirCallee::Static(_) => {
                    return self.compile_mir_method_call(
                        call,
                        has_expansion,
                        ResolvedCallOutputCount::Fixed(output_count),
                    )
                }
            }
        }
        if let Some(name) = call.workspace_first_name.as_ref() {
            let MirCallee::Static(identity) = &call.callee else {
                return Err(self
                    .compile_error("workspace-first call lowering expected a static callee")
                    .with_identifier(IDENT_MIR_CALL_TARGET_NAME_INVALID));
            };
            self.validate_workspace_first_static_call_callee(identity, call.fallback_policy)?;
            for arg in &call.args {
                self.compile_mir_call_arg(arg)?;
            }
            if has_expansion {
                self.emit_call(
                    Instr::CallWorkspaceFirstExpandMultiOutput {
                        name: name.0.clone(),
                        identity: identity.clone(),
                        fallback_policy: call.fallback_policy,
                        bare_identifier: call.bare_identifier,
                        specs,
                        out_count: output_count,
                    },
                    call,
                );
            } else {
                self.emit_call(
                    Instr::CallWorkspaceFirstMulti {
                        name: name.0.clone(),
                        identity: identity.clone(),
                        fallback_policy: call.fallback_policy,
                        bare_identifier: call.bare_identifier,
                        arg_count: call.args.len(),
                        out_count: output_count,
                        statement_echo: call.statement_echo,
                    },
                    call,
                );
            }
            return Ok(());
        }
        match &call.callee {
            MirCallee::Static(CallableIdentity::ExternalFunction {
                function,
                display_name,
            }) => {
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                let identity = CallableIdentity::ExternalFunction {
                    function: *function,
                    display_name: display_name.clone(),
                };
                if has_expansion {
                    self.emit_call(
                        Instr::CallFunctionExpandMultiOutput {
                            identity,
                            fallback_policy: call.fallback_policy,
                            specs,
                            out_count: output_count,
                        },
                        call,
                    );
                    return Ok(());
                }
                self.emit_call(
                    Instr::CallFunctionMulti {
                        identity,
                        fallback_policy: call.fallback_policy,
                        arg_count: call.args.len(),
                        out_count: output_count,
                    },
                    call,
                );
            }
            MirCallee::Static(CallableIdentity::BoundFunction(function)) => {
                // Session-resolved semantic calls can target functions compiled in prior
                // submissions; those do not exist in the current assembly layout and should
                // compile as regular semantic calls without nested-capture wiring.
                let captures = self
                    .layout
                    .as_ref()
                    .and_then(|layout| layout.functions.get(function))
                    .map(|layout| layout.captures.clone())
                    .unwrap_or_default();
                if let Some(capture_slots) =
                    self.semantic_capture_slots_for_call(*function, &captures)?
                {
                    for arg in &call.args {
                        self.compile_mir_call_arg(arg)?;
                    }
                    if has_expansion {
                        self.emit_call(
                            Instr::CallSemanticNestedFunctionExpandMultiOutput {
                                function: *function,
                                capture_slots,
                                specs,
                                out_count: output_count,
                            },
                            call,
                        );
                    } else {
                        self.emit_call(
                            Instr::CallSemanticNestedFunctionMulti {
                                function: *function,
                                capture_slots,
                                arg_count: call.args.len(),
                                out_count: output_count,
                            },
                            call,
                        );
                    }
                    return Ok(());
                }
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    self.emit_call(
                        Instr::CallSemanticFunctionExpandMultiOutput(
                            *function,
                            specs,
                            output_count,
                        ),
                        call,
                    );
                    return Ok(());
                }
                self.emit_call(
                    Instr::CallSemanticFunctionMulti(*function, call.args.len(), output_count),
                    call,
                );
            }
            MirCallee::Dynamic(_) => {
                self.compile_mir_operand(match &call.callee {
                    MirCallee::Dynamic(callee) => callee,
                    _ => unreachable!(),
                })?;
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    self.emit_call(Instr::CallFevalExpandMultiOutput(specs, output_count), call);
                } else {
                    self.emit_call(Instr::CallFevalMulti(call.args.len(), output_count), call);
                }
            }
            MirCallee::SuperConstructor {
                current_class,
                super_class,
            } => {
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    self.emit_call(
                        Instr::CallSuperConstructorExpandMultiOutput {
                            current_class: current_class.clone(),
                            super_class: super_class.clone(),
                            specs,
                            out_count: output_count,
                        },
                        call,
                    );
                } else {
                    self.emit_call(
                        Instr::CallSuperConstructorMulti {
                            current_class: current_class.clone(),
                            super_class: super_class.clone(),
                            arg_count: call.args.len(),
                            out_count: output_count,
                        },
                        call,
                    );
                }
            }
            MirCallee::SuperMethod {
                current_class,
                super_class,
                method,
            } => {
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    self.emit_call(
                        Instr::CallSuperMethodExpandMultiOutput {
                            current_class: current_class.clone(),
                            super_class: super_class.clone(),
                            method: method.clone(),
                            specs,
                            out_count: output_count,
                        },
                        call,
                    );
                } else {
                    self.emit_call(
                        Instr::CallSuperMethodMulti {
                            current_class: current_class.clone(),
                            super_class: super_class.clone(),
                            method: method.clone(),
                            arg_count: call.args.len(),
                            out_count: output_count,
                        },
                        call,
                    );
                }
            }
            MirCallee::Static(CallableIdentity::Builtin(id)) => {
                let name = self.mir_builtin_call_name(id)?;
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    self.emit_call(
                        Instr::CallBuiltinExpandMultiOutput(name, specs, output_count),
                        call,
                    );
                } else {
                    self.emit_call(
                        Instr::CallBuiltinMulti(name, call.args.len(), output_count),
                        call,
                    );
                }
            }
            MirCallee::Static(identity) => {
                let fallback_policy = call.fallback_policy;
                self.validate_static_call_callee(identity, fallback_policy)?;
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    self.emit_call(
                        Instr::CallFunctionExpandMultiOutput {
                            identity: identity.clone(),
                            fallback_policy,
                            specs,
                            out_count: output_count,
                        },
                        call,
                    );
                } else {
                    self.emit_call(
                        Instr::CallFunctionMulti {
                            identity: identity.clone(),
                            fallback_policy,
                            arg_count: call.args.len(),
                            out_count: output_count,
                        },
                        call,
                    );
                }
            }
        }
        Ok(())
    }

    fn compile_mir_assign(
        &mut self,
        place: &MirPlace,
        value: &MirRvalue,
        delete: bool,
    ) -> Result<(), CompileError> {
        if !delete {
            if let MirPlace::Index(_, indexing) = place {
                if indexing.result_context == IndexResultContext::DeletionTarget {
                    return Err(self
                        .compile_error(
                            "MIR assignment invariant violated: DeletionTarget index context requires delete mutation",
                        )
                        .with_identifier(IDENT_MIR_DELETION_CONTEXT_WITHOUT_DELETE_INVALID));
                }
                if indexing.result_context != IndexResultContext::AssignmentTarget {
                    return Err(self
                        .compile_error(
                            "MIR assignment invariant violated: indexed assignment target requires AssignmentTarget context",
                        )
                        .with_identifier(IDENT_MIR_INDEX_CONTEXT_INVALID));
                }
            }
        }
        if delete {
            let MirPlace::Index(_, indexing) = place else {
                return Err(self
                    .compile_error(
                        "MIR delete assignment invariant violated: delete mutation requires indexed assignment target",
                    )
                    .with_identifier(IDENT_MIR_DELETE_ASSIGNMENT_TARGET_INVALID));
            };
            if indexing.kind != IndexKind::Paren {
                return Err(self
                    .compile_error(
                        "MIR delete assignment invariant violated: delete mutation currently requires paren indexing",
                    )
                    .with_identifier(IDENT_MIR_DELETE_ASSIGNMENT_INDEX_KIND_INVALID));
            }
            if indexing.result_context != IndexResultContext::DeletionTarget {
                return Err(self
                    .compile_error(
                        "MIR delete assignment invariant violated: delete mutation requires DeletionTarget index context",
                    )
                    .with_identifier(IDENT_MIR_DELETE_ASSIGNMENT_CONTEXT_INVALID));
            }
            if !self.mir_delete_rhs_is_empty_tensor_literal(value) {
                return Err(self
                    .compile_error(
                        "MIR delete assignment requires an empty tensor literal RHS at compile boundary",
                    )
                    .with_identifier(IDENT_MIR_DELETE_ASSIGNMENT_RHS_INVALID));
            }
        }
        if place.requires_prepared_assignment() {
            return Err(self.compile_error(
                "expanded fixed assignment requires its canonical prepared producer/consumer",
            ));
        }
        match place {
            MirPlace::Local(_) | MirPlace::Binding(_) => {
                self.compile_mir_rvalue(value)?;
                let slot = self.mir_place_slot(place)?;
                self.emit(Instr::StoreVar(slot));
                Ok(())
            }
            MirPlace::Index(base, indexing) => {
                if let Ok(base_slot) = self.mir_place_slot(base) {
                    if delete {
                        self.emit(Instr::LoadVar(base_slot));
                    } else {
                        self.emit(match place.first_root_step() {
                            Some(runmat_mir::MirRootStep::Index(IndexKind::Brace)) => {
                                Instr::LoadVarForCellAssignment(base_slot)
                            }
                            _ => Instr::LoadVarForIndexAssignment(base_slot),
                        });
                    }
                    self.compile_mir_index_assignment_after_base(indexing, value, delete)?;
                    self.emit(Instr::StoreVar(base_slot));
                    return Ok(());
                }
                self.compile_mir_place_read(base)?;
                self.compile_mir_index_assignment_after_base(indexing, value, delete)?;
                self.emit_store_back_mir_member_chain(base, delete)
            }
            MirPlace::Member(base, member) => {
                self.compile_mir_member_base_for_assignment(base, false)?;
                self.compile_mir_rvalue(value)?;
                self.emit(Instr::StoreMemberOrInit(member.clone()));
                self.emit_store_back_mir_member_chain(base, false)
            }
            MirPlace::DynamicMember(base, member) => {
                self.compile_mir_member_base_for_assignment(base, false)?;
                self.compile_mir_operand(member)?;
                self.compile_mir_rvalue(value)?;
                self.emit(Instr::StoreMemberDynamicOrInit);
                self.emit_store_back_mir_member_chain(base, false)
            }
        }
    }

    fn compile_mir_fixed_assignment_target(
        &mut self,
        phase: &runmat_mir::MirFixedPreparation,
    ) -> Result<(), CompileError> {
        use crate::bytecode::BytecodeSubscriptStep as Step;
        use runmat_mir::{
            MirFixedPreparationPhase as Phase, MirFixedSelectorDestination as Destination,
        };
        phase
            .assignment
            .validate_index_contexts()
            .map_err(|error| {
                self.compile_error(error.to_string())
                    .with_identifier(error.identifier())
            })?;
        phase
            .validate()
            .map_err(|message| self.compile_error(message))?;
        let preparation = &phase.assignment;
        let place = &preparation.mutation.place;
        match &phase.phase {
            Phase::CaptureReceiver => {
                let root_slot = self.mir_place_root_slot(place)?;
                let root_creation =
                    place.assignment_root_creation(preparation.mutation.creation_policy);
                self.emit(Instr::BeginFixedAssignment {
                    source_statement: preparation.source_statement,
                    root_slot,
                });
                self.emit(Instr::BeginSequenceOutputTarget {
                    root_slot,
                    root_creation,
                });
            }
            Phase::BeginIndex { path_step } => {
                let Some(MirPlace::Index(_, indexing)) = preparation.path_step(*path_step) else {
                    return Err(self.compile_error("fixed index phase has no indexed path step"));
                };
                self.emit(Instr::BeginPreparedIndexSelectors {
                    component_count: if indexing.cell_expand_all {
                        0
                    } else {
                        indexing.components.len()
                    },
                });
            }
            Phase::EvaluateSelector {
                component,
                region,
                destination,
                path_step,
            } => {
                let previous = self.index_end_context.take();
                self.index_end_context = component.map(|position| {
                    let mut slots = Vec::new();
                    let mut preceding = 0;
                    if let Some(MirPlace::Index(_, indexing)) = preparation.path_step(*path_step) {
                        for (index, prior) in indexing.components.iter().enumerate() {
                            if let MirIndexComponent::Expansion(expansion) = prior {
                                if let MirCallArg::CapturedSequence(sequence) = &expansion.argument
                                {
                                    preceding += usize::from(index < position);
                                    slots.push(sequence.0);
                                }
                            }
                        }
                    }
                    IndexEndContext::Prepared {
                        component: position,
                        preceding,
                        expansion_slots: slots,
                    }
                });
                let result = (|| -> Result<(), CompileError> {
                    self.compile_mir_expression_steps(&region.steps)?;
                    match (destination, &region.argument) {
                        (Destination::Scalar(local), MirCallArg::Single(operand)) => {
                            self.compile_mir_operand(operand)?;
                            let slot = self.mir_local_slot(*local)?;
                            self.emit(Instr::StoreVar(slot));
                        }
                        (
                            Destination::Sequence(destination),
                            MirCallArg::CapturedSequence(source),
                        ) => {
                            self.emit(Instr::MoveCapturedSequence {
                                source_slot: source.0,
                                destination_slot: destination.0,
                            });
                        }
                        (Destination::Sequence(destination), MirCallArg::Expansion(source)) => {
                            self.compile_mir_sequence_capture(destination.0, source)?;
                        }
                        _ => {
                            return Err(
                                self.compile_error("fixed selector changes its scalar/CSL receipt")
                            )
                        }
                    }
                    Ok(())
                })();
                self.index_end_context = previous;
                result?;
            }
            Phase::FinishStep { path_step } => {
                let step = preparation
                    .path_step(*path_step)
                    .ok_or_else(|| self.compile_error("fixed path finish is outside its source"))?;
                let final_step = *path_step + 1 == preparation.path_len();
                let child_creation = place.assignment_child_creation(
                    *path_step + 1,
                    preparation.mutation.creation_policy,
                );
                let (endpoint, selector_context) = match step {
                    MirPlace::Member(_, member) => (Step::Member(member.clone()), None),
                    MirPlace::DynamicMember(_, member) => {
                        self.compile_mir_operand(member)?;
                        (Step::DynamicMember, None)
                    }
                    MirPlace::Index(_, indexing) => {
                        let component_count = if indexing.cell_expand_all {
                            0
                        } else {
                            indexing.components.len()
                        };
                        let mut selectors = Vec::with_capacity(indexing.components.len());
                        for component in &indexing.components {
                            selectors.push(match component {
                                MirIndexComponent::Colon => {
                                    crate::bytecode::BytecodeSubscriptSelector::Colon
                                }
                                MirIndexComponent::Expr(operand) => {
                                    self.compile_mir_operand(operand)?;
                                    crate::bytecode::BytecodeSubscriptSelector::Value
                                }
                                MirIndexComponent::Expansion(region) => {
                                    let (mut specs, _) = self.mir_call_arg_specs(
                                        std::slice::from_ref(&region.argument),
                                    )?;
                                    crate::bytecode::BytecodeSubscriptSelector::Expansion(
                                        specs.remove(0),
                                    )
                                }
                                _ => {
                                    return Err(self.compile_error(
                                        "fixed descriptor contains uncaptured selector work",
                                    ))
                                }
                            });
                        }
                        if indexing.cell_expand_all && final_step {
                            selectors.push(crate::bytecode::BytecodeSubscriptSelector::Colon);
                        }
                        if !final_step {
                            match indexing.kind {
                                IndexKind::Paren => self.emit(Instr::PrepareParenthesesPathStep {
                                    child_creation,
                                    component_count,
                                    selectors,
                                }),
                                IndexKind::Brace => self.emit(Instr::PrepareBracesPathStep {
                                    child_creation,
                                    component_count,
                                    selectors,
                                    expand_all: indexing.cell_expand_all,
                                }),
                            };
                            return Ok(());
                        }
                        let endpoint = match indexing.kind {
                            IndexKind::Paren => Step::Parentheses { selectors },
                            IndexKind::Brace => Step::Braces { selectors },
                        };
                        (endpoint, Some(component_count))
                    }
                    _ => return Err(self.compile_error("fixed destination has no path endpoint")),
                };
                if !final_step {
                    match endpoint {
                        Step::Member(member) => self.emit(Instr::PrepareMemberPathStep {
                            member,
                            child_creation,
                        }),
                        Step::DynamicMember => {
                            self.emit(Instr::PrepareDynamicMemberPathStep { child_creation })
                        }
                        _ => unreachable!("indexed prefix handled above"),
                    };
                    return Ok(());
                }
                self.emit(Instr::FinishFixedAssignmentTarget {
                    endpoint,
                    selector_context,
                    mutation: preparation.mutation.kind,
                });
                self.emit(Instr::LoadPreparedOutputCardinality);
                self.emit(Instr::Pop);
            }
        }
        Ok(())
    }

    fn compile_mir_member_base_for_assignment(
        &mut self,
        base: &MirPlace,
        allow_deletion_context: bool,
    ) -> Result<(), CompileError> {
        match base {
            MirPlace::Index(parent, indexing) => {
                self.compile_mir_place_read(parent)?;
                self.compile_mir_index_after_base(indexing, allow_deletion_context)
            }
            MirPlace::Member(parent, field) => {
                self.compile_mir_member_base_for_assignment(parent, allow_deletion_context)?;
                self.emit(Instr::LoadMemberOrInit(field.clone()));
                Ok(())
            }
            MirPlace::DynamicMember(parent, name) => {
                self.compile_mir_member_base_for_assignment(parent, allow_deletion_context)?;
                self.compile_mir_operand(name)?;
                self.emit(Instr::LoadMemberDynamicOrInit);
                Ok(())
            }
            _ => {
                let slot = self.mir_place_slot(base)?;
                self.emit(Instr::LoadVarForStructAssignment(slot));
                Ok(())
            }
        }
    }

    fn compile_mir_index_assignment_after_base(
        &mut self,
        indexing: &MirIndexing,
        value: &MirRvalue,
        delete: bool,
    ) -> Result<(), CompileError> {
        if indexing.kind == IndexKind::Paren
            && indexing
                .components
                .iter()
                .any(|component| matches!(component, MirIndexComponent::ContextualExpr(_)))
        {
            let (numeric_count, colon_mask, end_mask) =
                self.compile_contextual_slice_components(indexing)?;
            self.compile_mir_rvalue(value)?;
            self.emit(if delete {
                Instr::StoreSliceDelete(
                    indexing.components.len(),
                    numeric_count,
                    colon_mask,
                    end_mask,
                )
            } else {
                Instr::StoreSlice(
                    indexing.components.len(),
                    numeric_count,
                    colon_mask,
                    end_mask,
                )
            });
            return Ok(());
        }
        match indexing.kind {
            IndexKind::Paren => match indexing.plan {
                MirIndexPlan::Scalar => {
                    if indexing.components.len() > 2 {
                        let (numeric_count, colon_mask, end_mask) =
                            self.compile_mir_slice_components(indexing)?;
                        self.compile_mir_rvalue(value)?;
                        self.emit(if delete {
                            Instr::StoreSliceDelete(
                                indexing.components.len(),
                                numeric_count,
                                colon_mask,
                                end_mask,
                            )
                        } else {
                            Instr::StoreSlice(
                                indexing.components.len(),
                                numeric_count,
                                colon_mask,
                                end_mask,
                            )
                        });
                    } else {
                        self.compile_mir_scalar_index_components(indexing)?;
                        self.compile_mir_rvalue(value)?;
                        self.emit(if delete {
                            Instr::StoreIndexDelete(indexing.components.len())
                        } else {
                            Instr::StoreIndex(indexing.components.len())
                        });
                    }
                }
                MirIndexPlan::Slice => {
                    let (numeric_count, colon_mask, end_mask) =
                        self.compile_mir_slice_components(indexing)?;
                    self.compile_mir_rvalue(value)?;
                    self.emit(if delete {
                        Instr::StoreSliceDelete(
                            indexing.components.len(),
                            numeric_count,
                            colon_mask,
                            end_mask,
                        )
                    } else {
                        Instr::StoreSlice(
                            indexing.components.len(),
                            numeric_count,
                            colon_mask,
                            end_mask,
                        )
                    });
                }
                MirIndexPlan::Cell => {
                    return Err(self
                        .compile_error("MIR paren assignment lowering received cell index plan")
                        .with_identifier(IDENT_MIR_PAREN_CELL_PLAN_INVALID));
                }
            },
            IndexKind::Brace => {
                self.compile_mir_cell_index_components(
                    indexing,
                    IndexResultContext::AssignmentTarget,
                )?;
                self.compile_mir_rvalue(value)?;
                self.emit(if delete {
                    Instr::StoreIndexCellDelete {
                        num_indices: indexing.components.len(),
                    }
                } else {
                    Instr::StoreIndexCell {
                        num_indices: indexing.components.len(),
                    }
                });
            }
        };
        Ok(())
    }

    fn emit_store_back_mir_member_chain(
        &mut self,
        base: &MirPlace,
        allow_deletion_context: bool,
    ) -> Result<(), CompileError> {
        match base {
            MirPlace::Local(_) | MirPlace::Binding(_) => {
                let slot = self.mir_place_slot(base)?;
                self.emit(Instr::StoreVar(slot));
                Ok(())
            }
            MirPlace::Member(parent, field) => {
                self.compile_mir_member_base_for_assignment(parent, allow_deletion_context)?;
                self.emit(Instr::Swap);
                self.emit(Instr::StoreMember(field.clone()));
                self.emit_store_back_mir_member_chain(parent, allow_deletion_context)
            }
            MirPlace::DynamicMember(parent, name) => {
                let tmp = self.alloc_temp();
                self.emit(Instr::StoreVar(tmp));
                self.compile_mir_member_base_for_assignment(parent, allow_deletion_context)?;
                self.compile_mir_operand(name)?;
                self.emit(Instr::LoadVar(tmp));
                self.emit(Instr::StoreMemberDynamic);
                self.emit_store_back_mir_member_chain(parent, allow_deletion_context)
            }
            MirPlace::Index(parent, indexing) => {
                let tmp = self.alloc_temp();
                self.emit(Instr::StoreVar(tmp));
                self.compile_mir_place_read(parent)?;
                self.compile_mir_store_indexed_value_from_temp(
                    indexing,
                    tmp,
                    false,
                    allow_deletion_context,
                )?;
                self.emit_store_back_mir_member_chain(parent, allow_deletion_context)
            }
        }
    }

    fn compile_mir_place_read(&mut self, place: &MirPlace) -> Result<(), CompileError> {
        match place {
            MirPlace::Local(_) | MirPlace::Binding(_) => {
                let slot = self.mir_place_slot(place)?;
                self.emit(Instr::LoadVar(slot));
                Ok(())
            }
            MirPlace::Member(base, member) => {
                self.compile_mir_place_read(base)?;
                self.emit(Instr::LoadMember(member.clone()));
                Ok(())
            }
            MirPlace::DynamicMember(base, member) => {
                self.compile_mir_place_read(base)?;
                self.compile_mir_operand(member)?;
                self.emit(Instr::LoadMemberDynamic);
                Ok(())
            }
            MirPlace::Index(base, indexing) => {
                self.compile_mir_place_read(base)?;
                self.compile_mir_index_after_base(indexing, true)
            }
        }
    }

    fn compile_mir_index_after_base(
        &mut self,
        indexing: &MirIndexing,
        allow_deletion_context: bool,
    ) -> Result<(), CompileError> {
        let context_ok = if allow_deletion_context {
            mir_indexing_context_matches(
                indexing.result_context,
                IndexResultContext::AssignmentTarget,
            )
        } else {
            indexing.result_context == IndexResultContext::AssignmentTarget
        };
        if !context_ok {
            return Err(self
                .compile_error(
                    "MIR indexed helper-read invariant violated: lvalue base indexing requires AssignmentTarget context",
                )
                .with_identifier(IDENT_MIR_INDEX_CONTEXT_INVALID));
        }
        match indexing.kind {
            IndexKind::Paren => self.compile_mir_slice_index(indexing)?,
            IndexKind::Brace => {
                self.compile_mir_cell_index_components(
                    indexing,
                    IndexResultContext::AssignmentTarget,
                )?;
                self.emit(Instr::IndexCell {
                    num_indices: indexing.components.len(),
                });
            }
        }
        Ok(())
    }

    fn compile_mir_store_indexed_value_from_temp(
        &mut self,
        indexing: &MirIndexing,
        tmp: usize,
        delete: bool,
        allow_deletion_context: bool,
    ) -> Result<(), CompileError> {
        let context_ok = if allow_deletion_context {
            mir_indexing_context_matches(
                indexing.result_context,
                IndexResultContext::AssignmentTarget,
            )
        } else {
            indexing.result_context == IndexResultContext::AssignmentTarget
        };
        if !context_ok {
            return Err(self
                .compile_error(
                    "MIR indexed helper store-back invariant violated: assignment-index context must be AssignmentTarget",
                )
                .with_identifier(IDENT_MIR_INDEX_CONTEXT_INVALID));
        }
        if indexing.kind == IndexKind::Paren
            && indexing
                .components
                .iter()
                .any(|component| matches!(component, MirIndexComponent::ContextualExpr(_)))
        {
            let (numeric_count, colon_mask, end_mask) =
                self.compile_contextual_slice_components(indexing)?;
            self.emit(Instr::LoadVar(tmp));
            self.emit(if delete {
                Instr::StoreSliceDelete(
                    indexing.components.len(),
                    numeric_count,
                    colon_mask,
                    end_mask,
                )
            } else {
                Instr::StoreSlice(
                    indexing.components.len(),
                    numeric_count,
                    colon_mask,
                    end_mask,
                )
            });
            return Ok(());
        }
        match indexing.kind {
            IndexKind::Paren => {
                match indexing.plan {
                    MirIndexPlan::Scalar => {
                        if indexing.components.len() > 2 {
                            let (numeric_count, colon_mask, end_mask) =
                                self.compile_mir_slice_components(indexing)?;
                            self.emit(Instr::LoadVar(tmp));
                            self.emit(if delete {
                                Instr::StoreSliceDelete(
                                    indexing.components.len(),
                                    numeric_count,
                                    colon_mask,
                                    end_mask,
                                )
                            } else {
                                Instr::StoreSlice(
                                    indexing.components.len(),
                                    numeric_count,
                                    colon_mask,
                                    end_mask,
                                )
                            });
                        } else {
                            self.compile_mir_scalar_index_components(indexing)?;
                            self.emit(Instr::LoadVar(tmp));
                            self.emit(if delete {
                                Instr::StoreIndexDelete(indexing.components.len())
                            } else {
                                Instr::StoreIndex(indexing.components.len())
                            });
                        }
                    }
                    MirIndexPlan::Slice => {
                        let (numeric_count, colon_mask, end_mask) =
                            self.compile_mir_slice_components(indexing)?;
                        self.emit(Instr::LoadVar(tmp));
                        self.emit(if delete {
                            Instr::StoreSliceDelete(
                                indexing.components.len(),
                                numeric_count,
                                colon_mask,
                                end_mask,
                            )
                        } else {
                            Instr::StoreSlice(
                                indexing.components.len(),
                                numeric_count,
                                colon_mask,
                                end_mask,
                            )
                        });
                    }
                    MirIndexPlan::Cell => {
                        return Err(self
                            .compile_error("MIR paren assignment lowering received cell index plan")
                            .with_identifier(IDENT_MIR_PAREN_CELL_PLAN_INVALID));
                    }
                }
                Ok(())
            }
            IndexKind::Brace => {
                self.compile_mir_cell_index_components(
                    indexing,
                    IndexResultContext::AssignmentTarget,
                )?;
                self.emit(Instr::LoadVar(tmp));
                self.emit(if delete {
                    Instr::StoreIndexCellDelete {
                        num_indices: indexing.components.len(),
                    }
                } else {
                    Instr::StoreIndexCell {
                        num_indices: indexing.components.len(),
                    }
                });
                Ok(())
            }
        }
    }

    fn compile_mir_return(&mut self, values: &[MirOperand]) -> Result<(), CompileError> {
        match values.len() {
            0 => Ok(()),
            // Function outputs are read from the frame's output slots by the
            // caller, which decides from the requested count whether an
            // unassigned output is an error (nargout >= 1) or simply absent
            // (a statement call at nargout = 0). Loading the output here
            // would fail for an unassigned output before the caller decides.
            _ => {
                self.emit(Instr::Return);
                Ok(())
            }
        }
    }

    fn compile_mir_rvalue(&mut self, value: &MirRvalue) -> Result<(), CompileError> {
        match value {
            MirRvalue::Use(operand) => self.compile_mir_operand(operand),
            MirRvalue::SubscriptChain(chain) => self.compile_subscript_chain(chain, None),
            MirRvalue::Unary(op, operand) => {
                self.compile_mir_operand(operand)?;
                match op {
                    OperatorKind::UnaryPlus => self.emit(Instr::UPlus),
                    OperatorKind::UnaryMinus => self.emit(Instr::Neg),
                    OperatorKind::Not => self.emit(Instr::LogicalNot),
                    OperatorKind::Transpose => self.emit(Instr::Transpose),
                    OperatorKind::ConjugateTranspose => self.emit(Instr::ConjugateTranspose),
                    _ => {
                        return Err(self
                            .compile_error(format!("operator {op:?} is not a MIR unary operator"))
                            .with_identifier(IDENT_MIR_OPERATOR_UNSUPPORTED));
                    }
                };
                Ok(())
            }
            MirRvalue::Binary(left, op, right) => {
                match op {
                    OperatorKind::ShortCircuitAnd => {
                        return self.compile_mir_scalar_logical(left, &[], right, false);
                    }
                    OperatorKind::ShortCircuitOr => {
                        return self.compile_mir_scalar_logical(left, &[], right, true);
                    }
                    _ => {}
                }
                self.compile_mir_operand(left)?;
                self.compile_mir_operand(right)?;
                match op {
                    OperatorKind::Add => self.emit(Instr::Add),
                    OperatorKind::Subtract => self.emit(Instr::Sub),
                    OperatorKind::MatrixMultiply => self.emit(Instr::Mul),
                    OperatorKind::Mrdivide => self.emit(Instr::RightDiv),
                    OperatorKind::Mldivide => self.emit(Instr::LeftDiv),
                    OperatorKind::MatrixPower => self.emit(Instr::Pow),
                    OperatorKind::ElementwiseMultiply => self.emit(Instr::ElemMul),
                    OperatorKind::ElementwiseDivide => self.emit(Instr::ElemDiv),
                    OperatorKind::ElementwiseLeftDivide => self.emit(Instr::ElemLeftDiv),
                    OperatorKind::ElementwisePower => self.emit(Instr::ElemPow),
                    OperatorKind::Equal => self.emit(Instr::Equal),
                    OperatorKind::NotEqual => self.emit(Instr::NotEqual),
                    OperatorKind::Less => self.emit(Instr::Less),
                    OperatorKind::LessEqual => self.emit(Instr::LessEqual),
                    OperatorKind::Greater => self.emit(Instr::Greater),
                    OperatorKind::GreaterEqual => self.emit(Instr::GreaterEqual),
                    OperatorKind::ElementwiseAnd => self.emit(Instr::LogicalAnd),
                    OperatorKind::ElementwiseOr => self.emit(Instr::LogicalOr),
                    _ => {
                        return Err(self
                            .compile_error(format!(
                                "operator {op:?} is not supported in primary MIR lowering yet"
                            ))
                            .with_identifier(IDENT_MIR_OPERATOR_UNSUPPORTED));
                    }
                };
                Ok(())
            }
            MirRvalue::ShortCircuit {
                left,
                op,
                right_temps,
                right,
            } => match op {
                MirShortCircuitOp::And | MirShortCircuitOp::Or => self.compile_mir_scalar_logical(
                    left,
                    right_temps,
                    right,
                    *op == MirShortCircuitOp::Or,
                ),
                MirShortCircuitOp::ConditionalAnd => {
                    self.compile_mir_short_circuit_and(left, right_temps, right)
                }
                MirShortCircuitOp::ConditionalOr => {
                    self.compile_mir_short_circuit_or(left, right_temps, right)
                }
            },
            MirRvalue::Range { start, step, end } => {
                self.compile_mir_operand(start)?;
                if let Some(step) = step {
                    self.compile_mir_operand(step)?;
                    self.compile_mir_operand(end)?;
                    self.emit(Instr::CreateRange(true));
                } else {
                    self.compile_mir_operand(end)?;
                    self.emit(Instr::CreateRange(false));
                }
                Ok(())
            }
            MirRvalue::Call(call) => self.compile_mir_call(call),
            MirRvalue::Aggregate {
                kind,
                row_lengths,
                elements,
            } => self.compile_mir_aggregate(kind, row_lengths, elements),
            MirRvalue::StructLiteral { fields } => self.compile_mir_struct_literal(fields),
            MirRvalue::ObjectLiteral { class_name, fields } => {
                self.compile_mir_object_literal(class_name, fields)
            }
            MirRvalue::Index { base, indexing } => self.compile_mir_index(base, indexing),
            MirRvalue::Member {
                base,
                member,
                sequence_use,
            } => {
                self.compile_mir_operand(base)?;
                self.emit(Instr::LoadMemberSequence {
                    member: member.clone(),
                    selection: *sequence_use,
                });
                Ok(())
            }
            MirRvalue::DynamicMember {
                base,
                member,
                sequence_use,
            } => {
                self.compile_mir_operand(base)?;
                self.compile_mir_operand(member)?;
                self.emit(Instr::LoadMemberDynamicSequence {
                    selection: *sequence_use,
                });
                Ok(())
            }
            MirRvalue::WorkspaceFirstStaticProperty {
                workspace_name,
                class_name,
                property,
            } => {
                self.emit(Instr::LoadWorkspaceFirstStaticProperty {
                    name: workspace_name.0.clone(),
                    class_name: class_name.clone(),
                    property: property.clone(),
                });
                Ok(())
            }
            MirRvalue::MetaClass(name) => {
                // `?Name` is a meta.class value (MATLAB), or an empty
                // meta.class array when no class of that name exists.
                self.emit(Instr::LoadString(
                    name.0
                        .iter()
                        .map(|segment| segment.0.as_str())
                        .collect::<Vec<_>>()
                        .join("."),
                ));
                self.emit(Instr::CallBuiltinMulti(
                    "metaclass_literal".to_string(),
                    1,
                    1,
                ));
                Ok(())
            }
            MirRvalue::Colon => {
                self.emit(Instr::LoadConst(0.0));
                Ok(())
            }
            MirRvalue::End => {
                match self.index_end_context.clone() {
                    Some(IndexEndContext::Subscript {
                        component,
                        component_count,
                        preceding,
                        expansion_slots,
                    }) => {
                        self.emit(if expansion_slots.is_empty() {
                            Instr::LoadSubscriptEnd {
                                component,
                                component_count,
                            }
                        } else {
                            Instr::LoadExpandedSubscriptEnd {
                                component,
                                component_count,
                                preceding,
                                expansion_slots,
                            }
                        });
                    }
                    Some(IndexEndContext::Prepared {
                        component,
                        preceding,
                        expansion_slots,
                    }) => {
                        self.emit(Instr::LoadPreparedIndexEnd {
                            component,
                            preceding,
                            expansion_slots,
                        });
                    }
                    Some(IndexEndContext::Contextual(component)) => {
                        self.emit(Instr::LoadContextualIndexEnd { component });
                    }
                    None => {
                        return Err(self.compile_error(
                            "MIR end expression is not enclosed by a contextual index component",
                        ))
                    }
                }
                Ok(())
            }
            MirRvalue::Future {
                function,
                args,
                requested_outputs,
                ..
            } => {
                let (specs, has_expansion) = self.mir_call_arg_specs(args)?;
                for arg in args {
                    self.compile_mir_call_arg(arg)?;
                }
                let out_count = requested_outputs.executor_carrier_count().ok_or_else(|| {
                    self.compile_error(
                        "future output cardinality cannot be derived from an assignment destination",
                    )
                })?;
                if has_expansion {
                    self.emit(Instr::CreateSemanticFutureExpandMultiOutput(
                        *function, specs, out_count,
                    ));
                } else {
                    self.emit(Instr::CreateSemanticFuture(
                        *function,
                        args.len(),
                        out_count,
                    ));
                }
                Ok(())
            }
            MirRvalue::ExternalFuture {
                function,
                args,
                requested_outputs,
                ..
            } => self.compile_external_future(*function, args, *requested_outputs),
            MirRvalue::Spawn(operand) => {
                self.compile_mir_operand(operand)?;
                self.emit(Instr::Spawn);
                Ok(())
            }
            MirRvalue::Distributed(operation) => {
                use runmat_mir::parallel::MirDistributedOp;
                let instruction = match operation {
                    MirDistributedOp::Create {
                        id,
                        owner,
                        input,
                        scheme,
                    } => {
                        self.compile_mir_operand(input)?;
                        crate::BytecodeDistributedOp::Create {
                            id: *id,
                            owner: *owner,
                            scheme: scheme.clone(),
                        }
                    }
                    MirDistributedOp::Codistributed {
                        id,
                        owner,
                        input,
                        overload,
                        coordination,
                    } => {
                        self.compile_mir_operand(input)?;
                        let overload = match overload {
                            runmat_mir::parallel::MirCodistributedOverload::ReplicatedInputDefault => {
                                crate::BytecodeCodistributedOverload::ReplicatedInputDefault
                            }
                            runmat_mir::parallel::MirCodistributedOverload::CodistributorOrDesignatedWorker { operand } => {
                                self.compile_mir_operand(operand)?;
                                crate::BytecodeCodistributedOverload::CodistributorOrDesignatedWorker
                            }
                            runmat_mir::parallel::MirCodistributedOverload::DesignatedWorkerWithCodistributor { worker, codistributor } => {
                                self.compile_mir_operand(worker)?;
                                self.compile_mir_operand(codistributor)?;
                                crate::BytecodeCodistributedOverload::DesignatedWorkerWithCodistributor
                            }
                        };
                        crate::BytecodeDistributedOp::Codistributed {
                            id: *id,
                            owner: *owner,
                            overload,
                            coordination: *coordination,
                        }
                    }
                    MirDistributedOp::Build {
                        id,
                        owner,
                        local_part,
                        codistributor,
                        validation,
                        coordination,
                    } => {
                        self.compile_mir_operand(local_part)?;
                        if let Some(codistributor) = codistributor {
                            self.compile_mir_operand(codistributor)?;
                        }
                        let validation = match validation {
                            runmat_mir::parallel::MirDistributedBuildValidation::ValidateAcrossWorkers => {
                                crate::BytecodeDistributedBuildValidation::ValidateAcrossWorkers
                            }
                            runmat_mir::parallel::MirDistributedBuildValidation::NoCommunication => {
                                crate::BytecodeDistributedBuildValidation::NoCommunication
                            }
                            runmat_mir::parallel::MirDistributedBuildValidation::RuntimeOption(option) => {
                                self.compile_mir_operand(option)?;
                                crate::BytecodeDistributedBuildValidation::RuntimeOption
                            }
                        };
                        crate::BytecodeDistributedOp::Build {
                            id: *id,
                            owner: *owner,
                            has_codistributor: codistributor.is_some(),
                            validation,
                            coordination: *coordination,
                        }
                    }
                    MirDistributedOp::LocalPart { value } => {
                        self.compile_mir_operand(value)?;
                        crate::BytecodeDistributedOp::LocalPart
                    }
                    MirDistributedOp::Materialize { value } => {
                        self.compile_mir_operand(value)?;
                        crate::BytecodeDistributedOp::Materialize
                    }
                    MirDistributedOp::Codistributor { value } => {
                        self.compile_mir_operand(value)?;
                        crate::BytecodeDistributedOp::Codistributor
                    }
                    MirDistributedOp::GlobalIndices {
                        value,
                        dimension,
                        lab,
                        requested_outputs,
                    } => {
                        self.compile_mir_operand(value)?;
                        self.compile_mir_operand(dimension)?;
                        if let Some(lab) = lab {
                            self.compile_mir_operand(lab)?;
                        }
                        crate::BytecodeDistributedOp::GlobalIndices {
                            has_lab: lab.is_some(),
                            requested_outputs: *requested_outputs,
                        }
                    }
                    MirDistributedOp::Redistribute {
                        value,
                        codistributor,
                    } => {
                        self.compile_mir_operand(value)?;
                        self.compile_mir_operand(codistributor)?;
                        crate::BytecodeDistributedOp::Redistribute
                    }
                };
                self.emit(Instr::Distributed(instruction));
                Ok(())
            }
            MirRvalue::Collective(operation) => {
                for operand in operation.operands() {
                    self.compile_mir_operand(operand)?;
                }
                use runmat_mir::parallel::MirCollectiveOp;
                let (id, operation) = match operation {
                    MirCollectiveOp::Barrier { id } => (*id, crate::BytecodeCollectiveOp::Barrier),
                    MirCollectiveOp::Broadcast { id, input, .. } => (
                        *id,
                        crate::BytecodeCollectiveOp::Broadcast {
                            has_input: input.is_some(),
                        },
                    ),
                    MirCollectiveOp::Gather { id, .. } => {
                        (*id, crate::BytecodeCollectiveOp::Gather)
                    }
                    MirCollectiveOp::Scatter { id, .. } => {
                        (*id, crate::BytecodeCollectiveOp::Scatter)
                    }
                    MirCollectiveOp::AllGather { id, .. } => {
                        (*id, crate::BytecodeCollectiveOp::AllGather)
                    }
                    MirCollectiveOp::Reduce { id, operator, .. } => (
                        *id,
                        crate::BytecodeCollectiveOp::Reduce {
                            operator: *operator,
                        },
                    ),
                    MirCollectiveOp::AllReduce { id, operator, .. } => (
                        *id,
                        crate::BytecodeCollectiveOp::AllReduce {
                            operator: *operator,
                        },
                    ),
                    MirCollectiveOp::Cat { id, root, .. } => (
                        *id,
                        crate::BytecodeCollectiveOp::Cat {
                            has_root: root.is_some(),
                        },
                    ),
                    MirCollectiveOp::FunctionalReduce { id, root, .. } => (
                        *id,
                        crate::BytecodeCollectiveOp::FunctionalReduce {
                            has_root: root.is_some(),
                        },
                    ),
                    MirCollectiveOp::Send { id, tag, .. } => (
                        *id,
                        crate::BytecodeCollectiveOp::Send {
                            has_tag: tag.is_some(),
                        },
                    ),
                    MirCollectiveOp::Receive {
                        id,
                        source,
                        tag,
                        requested_outputs,
                    } => (
                        *id,
                        crate::BytecodeCollectiveOp::Receive {
                            has_source: source.is_some(),
                            has_tag: tag.is_some(),
                            requested_outputs: *requested_outputs,
                        },
                    ),
                    MirCollectiveOp::SendReceive { id, tag, .. } => (
                        *id,
                        crate::BytecodeCollectiveOp::SendReceive {
                            has_tag: tag.is_some(),
                        },
                    ),
                    MirCollectiveOp::Probe {
                        id, source, tag, ..
                    } => (
                        *id,
                        crate::BytecodeCollectiveOp::Probe {
                            has_source: source.is_some(),
                            has_tag: tag.is_some(),
                        },
                    ),
                };
                self.emit(Instr::Collective { id, operation });
                Ok(())
            }
        }
    }

    fn compile_mir_scalar_logical(
        &mut self,
        left: &MirOperand,
        right_temps: &[MirStmt],
        right: &MirOperand,
        is_or: bool,
    ) -> Result<(), CompileError> {
        let branch = if is_or { Instr::OrOr } else { Instr::AndAnd };
        self.compile_mir_operand(left)?;
        let lhs = self.emit(branch(usize::MAX));
        for (index, stmt) in right_temps.iter().enumerate() {
            let next = right_temps.get(index + 1).map(|statement| &statement.kind);
            self.compile_mir_stmt(stmt, next)?;
        }
        self.compile_mir_operand(right)?;
        let rhs = self.emit(branch(usize::MAX));
        self.emit(Instr::LoadBool(!is_or));
        let end = self.emit(Instr::Jump(usize::MAX));
        let determined = self.instructions.len();
        self.emit(Instr::LoadBool(is_or));
        self.patch(lhs, branch(determined));
        self.patch(rhs, branch(determined));
        self.patch(end, Instr::Jump(self.instructions.len()));
        Ok(())
    }

    fn compile_mir_short_circuit_and(
        &mut self,
        left: &MirOperand,
        right_temps: &[MirStmt],
        right: &MirOperand,
    ) -> Result<(), CompileError> {
        self.compile_mir_operand(left)?;
        let lhs_false = self.emit(Instr::JumpIfFalse(usize::MAX));
        for (index, stmt) in right_temps.iter().enumerate() {
            let next = right_temps.get(index + 1).map(|statement| &statement.kind);
            self.compile_mir_stmt(stmt, next)?;
        }
        self.compile_mir_operand(right)?;
        let rhs_false = self.emit(Instr::JumpIfFalse(usize::MAX));
        self.emit(Instr::LoadBool(true));
        let end = self.emit(Instr::Jump(usize::MAX));
        let false_pc = self.instructions.len();
        self.emit(Instr::LoadBool(false));
        let end_pc = self.instructions.len();
        self.patch(lhs_false, Instr::JumpIfFalse(false_pc));
        self.patch(rhs_false, Instr::JumpIfFalse(false_pc));
        self.patch(end, Instr::Jump(end_pc));
        Ok(())
    }

    fn compile_mir_short_circuit_or(
        &mut self,
        left: &MirOperand,
        right_temps: &[MirStmt],
        right: &MirOperand,
    ) -> Result<(), CompileError> {
        self.compile_mir_operand(left)?;
        let lhs_false = self.emit(Instr::JumpIfFalse(usize::MAX));
        self.emit(Instr::LoadBool(true));
        let end = self.emit(Instr::Jump(usize::MAX));
        let right_pc = self.instructions.len();
        self.patch(lhs_false, Instr::JumpIfFalse(right_pc));
        for (index, stmt) in right_temps.iter().enumerate() {
            let next = right_temps.get(index + 1).map(|statement| &statement.kind);
            self.compile_mir_stmt(stmt, next)?;
        }
        self.compile_mir_operand(right)?;
        let rhs_false = self.emit(Instr::JumpIfFalse(usize::MAX));
        self.emit(Instr::LoadBool(true));
        let rhs_end = self.emit(Instr::Jump(usize::MAX));
        let rhs_false_pc = self.instructions.len();
        self.emit(Instr::LoadBool(false));
        let end_pc = self.instructions.len();
        self.patch(rhs_false, Instr::JumpIfFalse(rhs_false_pc));
        self.patch(rhs_end, Instr::Jump(end_pc));
        self.patch(end, Instr::Jump(end_pc));
        Ok(())
    }

    fn compile_mir_call(&mut self, call: &MirCall) -> Result<(), CompileError> {
        if call.authored_arguments.is_none() && self.try_compile_parallel_call(call)? {
            return Ok(());
        }
        let requested_outputs = self.resolved_call_output_count(call)?;

        self.compile_mir_call_with_output_count(call, requested_outputs)
    }

    fn compile_authored_free_call(
        &mut self,
        call: &MirCall,
        requested_outputs: ResolvedCallOutputCount,
    ) -> Result<(), CompileError> {
        let invalid = || {
            self.compile_error("invalid authored free-call argument provenance")
                .with_identifier("RunMat:Call:AuthoredArguments")
        };
        let Some(layout) = &call.authored_arguments else {
            return Err(invalid());
        };
        call.validate_authored_free_arguments().map_err(|message| {
            self.compile_error(message)
                .with_identifier("RunMat:Call:AuthoredArguments")
        })?;
        let target = match &call.callee {
            MirCallee::Static(CallableIdentity::Builtin(id)) if id.0 == "run" => {
                AuthoredFreeCallTarget::WorkspaceRun
            }
            _ => return Err(invalid()),
        };
        let (specs, _) = self.mir_call_arg_specs(&call.args)?;
        let instruction = Instr::CallAuthoredFree {
            target,
            workspace_first: call.workspace_first_name.is_some(),
            specs,
            layout: layout.as_ref().clone(),
            outputs: match requested_outputs {
                ResolvedCallOutputCount::Fixed(count) => AuthoredFreeCallOutputs::Fixed(count),
                ResolvedCallOutputCount::FromSlot(slot) => AuthoredFreeCallOutputs::FromSlot(slot),
            },
        };
        instruction
            .validate_authored_free_call()
            .map_err(|error| self.compile_error(error))?;
        for arg in &call.args {
            self.compile_mir_call_arg(arg)?;
        }
        self.emit_call(instruction, call);
        Ok(())
    }

    fn compile_mir_call_with_output_count(
        &mut self,
        call: &MirCall,
        requested_outputs: ResolvedCallOutputCount,
    ) -> Result<(), CompileError> {
        if call.authored_arguments.is_some() {
            return self.compile_authored_free_call(call, requested_outputs);
        }
        // A getSecret statement or assignment echo is masked through the
        // dedicated instruction; every other use is an ordinary builtin call.
        let script_secret = matches!(&call.callee, MirCallee::Static(CallableIdentity::Builtin(id))
            if id.0 == runmat_mir::SCRIPT_SECRET_BUILTIN);
        if let (true, Some(mode), [MirCallArg::Single(argument)]) = (
            script_secret,
            call.local_script_secret,
            call.args.as_slice(),
        ) {
            if matches!(requested_outputs, ResolvedCallOutputCount::Fixed(count) if count == mode.requested_outputs())
                && call.syntax == CallSyntax::Plain
                && call.workspace_first_name.is_none()
                && !call.bare_identifier
            {
                self.compile_mir_operand(argument)?;
                self.emit_call(Instr::CallLocalScriptSecret(mode), call);
                return Ok(());
            }
        }
        let (specs, has_expansion) = self.mir_call_arg_specs(&call.args)?;
        if matches!(call.syntax, CallSyntax::Method | CallSyntax::DottedInvoke) {
            match &call.callee {
                MirCallee::Static(
                    CallableIdentity::BoundFunction(_) | CallableIdentity::ExternalFunction { .. },
                ) => {}
                MirCallee::SuperMethod { .. } => {}
                MirCallee::SuperConstructor { .. } => {
                    return Err(self
                        .compile_error("MIR method-call lowering found super-constructor callee")
                        .with_identifier(IDENT_MIR_METHOD_CALL_CALLEE_INVALID));
                }
                MirCallee::Dynamic(_) => {
                    return Err(self
                        .compile_error(
                            "MIR method-call lowering expected a non-semantic static callee",
                        )
                        .with_identifier(IDENT_MIR_METHOD_CALL_CALLEE_INVALID));
                }
                MirCallee::Static(_) => {
                    return self.compile_mir_method_call(call, has_expansion, requested_outputs)
                }
            }
        }
        if let Some(name) = call.workspace_first_name.as_ref() {
            let MirCallee::Static(identity) = &call.callee else {
                return Err(self
                    .compile_error("workspace-first call lowering expected a static callee")
                    .with_identifier(IDENT_MIR_CALL_TARGET_NAME_INVALID));
            };
            self.validate_workspace_first_static_call_callee(identity, call.fallback_policy)?;
            for arg in &call.args {
                self.compile_mir_call_arg(arg)?;
            }
            if has_expansion {
                match requested_outputs {
                    ResolvedCallOutputCount::Fixed(out_count) => {
                        self.emit_call(
                            Instr::CallWorkspaceFirstExpandMultiOutput {
                                name: name.0.clone(),
                                identity: identity.clone(),
                                fallback_policy: call.fallback_policy,
                                bare_identifier: call.bare_identifier,
                                specs,
                                out_count,
                            },
                            call,
                        );
                    }
                    ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                        self.emit_call(
                            Instr::CallWorkspaceFirstExpandMultiOutputUsingOutputSlot {
                                name: name.0.clone(),
                                identity: identity.clone(),
                                fallback_policy: call.fallback_policy,
                                bare_identifier: call.bare_identifier,
                                specs,
                                out_count_slot,
                            },
                            call,
                        );
                    }
                }
            } else {
                match requested_outputs {
                    ResolvedCallOutputCount::Fixed(out_count) => {
                        self.emit_call(
                            Instr::CallWorkspaceFirstMulti {
                                name: name.0.clone(),
                                identity: identity.clone(),
                                fallback_policy: call.fallback_policy,
                                bare_identifier: call.bare_identifier,
                                arg_count: call.args.len(),
                                out_count,
                                statement_echo: call.statement_echo,
                            },
                            call,
                        );
                    }
                    ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                        self.emit_call(
                            Instr::CallWorkspaceFirstMultiUsingOutputSlot {
                                name: name.0.clone(),
                                identity: identity.clone(),
                                fallback_policy: call.fallback_policy,
                                bare_identifier: call.bare_identifier,
                                arg_count: call.args.len(),
                                out_count_slot,
                            },
                            call,
                        );
                    }
                }
            }
            return Ok(());
        }
        match &call.callee {
            MirCallee::Static(CallableIdentity::ExternalFunction {
                function,
                display_name,
            }) => {
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                let identity = CallableIdentity::ExternalFunction {
                    function: *function,
                    display_name: display_name.clone(),
                };
                if has_expansion {
                    let instruction = match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            Instr::CallFunctionExpandMultiOutput {
                                identity,
                                fallback_policy: call.fallback_policy,
                                specs,
                                out_count,
                            }
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            Instr::CallFunctionExpandMultiOutputUsingOutputSlot {
                                identity,
                                fallback_policy: call.fallback_policy,
                                specs,
                                out_count_slot,
                            }
                        }
                    };
                    self.emit_call(instruction, call);
                } else {
                    match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            self.emit_call(
                                Instr::CallFunctionMulti {
                                    identity,
                                    fallback_policy: call.fallback_policy,
                                    arg_count: call.args.len(),
                                    out_count,
                                },
                                call,
                            );
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            self.emit_call(
                                Instr::CallFunctionMultiUsingOutputSlot {
                                    identity,
                                    fallback_policy: call.fallback_policy,
                                    arg_count: call.args.len(),
                                    out_count_slot,
                                },
                                call,
                            );
                        }
                    }
                }
            }
            MirCallee::Static(CallableIdentity::BoundFunction(function)) => {
                // Session-resolved semantic calls can target functions compiled in prior
                // submissions; those do not exist in the current assembly layout and should
                // compile as regular semantic calls without nested-capture wiring.
                let captures = self
                    .layout
                    .as_ref()
                    .and_then(|layout| layout.functions.get(function))
                    .map(|layout| layout.captures.clone())
                    .unwrap_or_default();
                if let Some(capture_slots) =
                    self.semantic_capture_slots_for_call(*function, &captures)?
                {
                    for arg in &call.args {
                        self.compile_mir_call_arg(arg)?;
                    }
                    if has_expansion {
                        let instruction = match requested_outputs {
                            ResolvedCallOutputCount::Fixed(out_count) => {
                                Instr::CallSemanticNestedFunctionExpandMultiOutput {
                                    function: *function,
                                    capture_slots,
                                    specs,
                                    out_count,
                                }
                            }
                            ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                                Instr::CallSemanticNestedFunctionExpandMultiOutputUsingOutputSlot {
                                    function: *function,
                                    capture_slots,
                                    specs,
                                    out_count_slot,
                                }
                            }
                        };
                        self.emit_call(instruction, call);
                    } else {
                        match requested_outputs {
                            ResolvedCallOutputCount::Fixed(out_count) => {
                                self.emit_call(
                                    Instr::CallSemanticNestedFunctionMulti {
                                        function: *function,
                                        capture_slots,
                                        arg_count: call.args.len(),
                                        out_count,
                                    },
                                    call,
                                );
                            }
                            ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                                self.emit_call(
                                    Instr::CallSemanticNestedFunctionMultiUsingOutputSlot {
                                        function: *function,
                                        capture_slots,
                                        arg_count: call.args.len(),
                                        out_count_slot,
                                    },
                                    call,
                                );
                            }
                        }
                    }
                    return Ok(());
                }
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    let instruction = match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            Instr::CallSemanticFunctionExpandMultiOutput(
                                *function, specs, out_count,
                            )
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            Instr::CallFunctionExpandMultiOutputUsingOutputSlot {
                                identity: CallableIdentity::BoundFunction(*function),
                                fallback_policy: runmat_hir::CallableFallbackPolicy::None,
                                specs,
                                out_count_slot,
                            }
                        }
                    };
                    self.emit_call(instruction, call);
                } else {
                    match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            self.emit_call(
                                Instr::CallSemanticFunctionMulti(
                                    *function,
                                    call.args.len(),
                                    out_count,
                                ),
                                call,
                            );
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            self.emit_call(
                                Instr::CallSemanticFunctionMultiUsingOutputSlot(
                                    *function,
                                    call.args.len(),
                                    out_count_slot,
                                ),
                                call,
                            );
                        }
                    }
                }
            }
            MirCallee::SuperConstructor {
                current_class,
                super_class,
            } => {
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                let requested_outputs = requested_outputs.require_fixed(
                    self,
                    "dynamic output count is not supported for super constructor calls",
                )?;
                if has_expansion {
                    self.emit_call(
                        Instr::CallSuperConstructorExpandMultiOutput {
                            current_class: current_class.clone(),
                            super_class: super_class.clone(),
                            specs,
                            out_count: requested_outputs,
                        },
                        call,
                    );
                } else {
                    self.emit_call(
                        Instr::CallSuperConstructorMulti {
                            current_class: current_class.clone(),
                            super_class: super_class.clone(),
                            arg_count: call.args.len(),
                            out_count: requested_outputs,
                        },
                        call,
                    );
                }
            }
            MirCallee::SuperMethod {
                current_class,
                super_class,
                method,
            } => {
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                let requested_outputs = requested_outputs.require_fixed(
                    self,
                    "dynamic output count is not supported for super method calls",
                )?;
                if has_expansion {
                    self.emit_call(
                        Instr::CallSuperMethodExpandMultiOutput {
                            current_class: current_class.clone(),
                            super_class: super_class.clone(),
                            method: method.clone(),
                            specs,
                            out_count: requested_outputs,
                        },
                        call,
                    );
                } else {
                    self.emit_call(
                        Instr::CallSuperMethodMulti {
                            current_class: current_class.clone(),
                            super_class: super_class.clone(),
                            method: method.clone(),
                            arg_count: call.args.len(),
                            out_count: requested_outputs,
                        },
                        call,
                    );
                }
            }
            MirCallee::Dynamic(callee) => {
                self.compile_mir_operand(callee)?;
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            self.emit_call(
                                Instr::CallFevalExpandMultiOutput(specs, out_count),
                                call,
                            );
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            self.emit_call(
                                Instr::CallFevalExpandMultiOutputUsingOutputSlot(
                                    specs,
                                    out_count_slot,
                                ),
                                call,
                            );
                        }
                    }
                } else {
                    match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            self.emit_call(Instr::CallFevalMulti(call.args.len(), out_count), call);
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            self.emit_call(
                                Instr::CallFevalMultiUsingOutputSlot(
                                    call.args.len(),
                                    out_count_slot,
                                ),
                                call,
                            );
                        }
                    }
                }
            }
            MirCallee::Static(CallableIdentity::Builtin(id)) => {
                let name = self.mir_builtin_call_name(id)?;
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => self.emit_call(
                            Instr::CallBuiltinExpandMultiOutput(name, specs, out_count),
                            call,
                        ),
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => self.emit_call(
                            Instr::CallBuiltinExpandMultiOutputUsingOutputSlot(
                                name,
                                specs,
                                out_count_slot,
                            ),
                            call,
                        ),
                    };
                } else {
                    match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            self.emit_call(
                                Instr::CallBuiltinMulti(name, call.args.len(), out_count),
                                call,
                            );
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            self.emit_call(
                                Instr::CallBuiltinMultiUsingOutputSlot(
                                    name,
                                    call.args.len(),
                                    out_count_slot,
                                ),
                                call,
                            );
                        }
                    }
                }
            }
            MirCallee::Static(identity) => {
                let fallback_policy = call.fallback_policy;
                self.validate_static_call_callee(identity, fallback_policy)?;
                for arg in &call.args {
                    self.compile_mir_call_arg(arg)?;
                }
                if has_expansion {
                    let instruction = match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            Instr::CallFunctionExpandMultiOutput {
                                identity: identity.clone(),
                                fallback_policy,
                                specs,
                                out_count,
                            }
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            Instr::CallFunctionExpandMultiOutputUsingOutputSlot {
                                identity: identity.clone(),
                                fallback_policy,
                                specs,
                                out_count_slot,
                            }
                        }
                    };
                    self.emit_call(instruction, call);
                } else {
                    match requested_outputs {
                        ResolvedCallOutputCount::Fixed(out_count) => {
                            self.emit_call(
                                Instr::CallFunctionMulti {
                                    identity: identity.clone(),
                                    fallback_policy,
                                    arg_count: call.args.len(),
                                    out_count,
                                },
                                call,
                            );
                        }
                        ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                            self.emit_call(
                                Instr::CallFunctionMultiUsingOutputSlot {
                                    identity: identity.clone(),
                                    fallback_policy,
                                    arg_count: call.args.len(),
                                    out_count_slot,
                                },
                                call,
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn call_requested_output_count(
        &self,
        call: &MirCall,
    ) -> Result<ResolvedCallOutputCount, CompileError> {
        match call.requested_outputs {
            RequestedOutputCount::CurrentFunctionNargout => {
                let slot = self.current_function_nargout_slot()?;
                Ok(ResolvedCallOutputCount::FromSlot(slot))
            }
            RequestedOutputCount::DestinationSequenceCardinality => Err(self.compile_error(
                "destination-cardinality output request requires a sequence assignment",
            )),
            _ => Ok(ResolvedCallOutputCount::Fixed(
                call.requested_outputs.known_count().ok_or_else(|| {
                    self.compile_error("call output count is not statically known")
                })?,
            )),
        }
    }

    fn resolved_call_output_count(
        &self,
        call: &MirCall,
    ) -> Result<ResolvedCallOutputCount, CompileError> {
        self.call_requested_output_count(call)
    }

    fn current_function_nargout_slot(&self) -> Result<usize, CompileError> {
        let layout = self
            .layout
            .as_ref()
            .ok_or_else(|| self.compile_error("compiler missing VM layout"))?;
        let function = self
            .function
            .ok_or_else(|| self.compile_error("compiler missing selected function"))?;
        let function_layout = layout.functions.get(&function).ok_or_else(|| {
            self.compile_error(format!("missing VM layout for function {function:?}"))
        })?;
        let slot = function_layout.frame_abi.implicit_nargout.ok_or_else(|| {
            self.compile_error(
                "dynamic requested output count requires function implicit nargout slot",
            )
        })?;
        Ok(slot.0)
    }

    fn output_count_for_targets(
        &self,
        targets: &runmat_mir::MirOutputTargetList,
    ) -> Result<usize, CompileError> {
        targets
            .validate_fixed_arity("MIR multi-assign")
            .map_err(|message| self.compile_error(message))
    }

    fn validate_static_call_callee(
        &self,
        identity: &CallableIdentity,
        fallback_policy: CallableFallbackPolicy,
    ) -> Result<(), CompileError> {
        if !fallback_policy.supports_vm_static_call() {
            return Err(self
                .compile_error(format!(
                    "MIR call fallback policy {:?} is not supported for static callee {:?}",
                    fallback_policy, identity
                ))
                .with_identifier(IDENT_MIR_CALL_FALLBACK_POLICY_UNSUPPORTED));
        }
        if self.mir_runtime_name_callee(identity).is_none() {
            return Err(self
                .compile_error(format!(
                    "MIR static call callee identity {:?} is missing a valid runtime name shape",
                    identity
                ))
                .with_identifier(IDENT_MIR_CALL_TARGET_NAME_INVALID));
        }
        Ok(())
    }

    fn validate_workspace_first_static_call_callee(
        &self,
        identity: &CallableIdentity,
        fallback_policy: CallableFallbackPolicy,
    ) -> Result<(), CompileError> {
        if matches!(fallback_policy, CallableFallbackPolicy::None) {
            return match identity {
                CallableIdentity::Builtin(runmat_hir::BuiltinId(name)) if !name.trim().is_empty() => {
                    Ok(())
                }
                // Workspace lookup still runs first. If it misses, the typed
                // function identity is sufficient to dispatch without a name fallback.
                CallableIdentity::BoundFunction(_) | CallableIdentity::ExternalFunction { .. } => {
                    Ok(())
                }
                _ => Err(self
                    .compile_error(format!(
                        "MIR workspace-first call fallback policy {:?} is not supported for static callee {:?}",
                        fallback_policy, identity
                    ))
                    .with_identifier(IDENT_MIR_CALL_FALLBACK_POLICY_UNSUPPORTED)),
            };
        }
        self.validate_static_call_callee(identity, fallback_policy)
    }

    fn mir_runtime_name_callee(&self, callee: &CallableIdentity) -> Option<String> {
        match callee {
            CallableIdentity::Builtin(runmat_hir::BuiltinId(name)) => {
                let trimmed = name.trim();
                (!trimmed.is_empty()).then_some(trimmed.to_string())
            }
            CallableIdentity::DynamicName(runmat_hir::SymbolName(name)) => {
                let trimmed = name.trim();
                (!trimmed.is_empty()).then_some(trimmed.to_string())
            }
            CallableIdentity::ExternalName(runmat_hir::QualifiedName(segments))
                if segments.len() > 1
                    && segments.iter().all(|segment| !segment.0.trim().is_empty()) =>
            {
                Some(
                    segments
                        .iter()
                        .map(|segment| segment.0.trim())
                        .collect::<Vec<_>>()
                        .join("."),
                )
            }
            CallableIdentity::Imported(path) => imported_handle_runtime_name(path),
            _ => None,
        }
    }

    fn mir_method_or_member_callee_supported(&self, callee: &CallableIdentity) -> bool {
        match callee {
            CallableIdentity::DynamicName(runmat_hir::SymbolName(name))
            | CallableIdentity::Method(runmat_hir::MethodId(name)) => !name.trim().is_empty(),
            CallableIdentity::ExternalName(runmat_hir::QualifiedName(segments)) => {
                segments.len() == 1 && !segments[0].0.trim().is_empty()
            }
            _ => false,
        }
    }

    fn compile_mir_method_call(
        &mut self,
        call: &MirCall,
        has_expansion: bool,
        requested_outputs: ResolvedCallOutputCount,
    ) -> Result<(), CompileError> {
        let MirCallee::Static(identity) = &call.callee else {
            return Err(self
                .compile_error("internal error: method-call lowering expected a static callee")
                .with_identifier(IDENT_MIR_METHOD_CALL_CALLEE_INVALID));
        };
        let identity = identity.clone();
        let fallback_policy = call.fallback_policy;
        if !fallback_policy.supports_vm_method_or_member_call() {
            return Err(self
                .compile_error(format!(
                    "MIR method-call fallback policy {:?} is not supported for callee {:?}",
                    fallback_policy, identity
                ))
                .with_identifier(IDENT_MIR_METHOD_FALLBACK_POLICY_UNSUPPORTED));
        }
        if !self.mir_method_or_member_callee_supported(&identity) {
            return Err(self
                .compile_error(format!(
                    "MIR method-call callee identity {:?} is not supported for method/member dispatch",
                    identity
                ))
                .with_identifier(IDENT_MIR_METHOD_CALL_CALLEE_INVALID));
        }
        if call.args.is_empty() {
            return Err(self
                .compile_error("MIR method calls require a base receiver")
                .with_identifier(IDENT_MIR_METHOD_CALL_RECEIVER_MISSING));
        }
        for arg in &call.args {
            self.compile_mir_call_arg(arg)?;
        }
        let output_count = match requested_outputs {
            ResolvedCallOutputCount::Fixed(count) => count,
            ResolvedCallOutputCount::FromSlot(out_count_slot) => {
                let (specs, _) = self.mir_call_arg_specs(&call.args)?;
                self.emit_call(
                    Instr::CallMethodOrMemberIndexExpandMultiOutputUsingOutputSlot {
                        identity,
                        fallback_policy,
                        specs,
                        out_count_slot,
                    },
                    call,
                );
                return Ok(());
            }
        };
        if has_expansion {
            let (specs, _) = self.mir_call_arg_specs(&call.args)?;
            self.emit_call(
                Instr::CallMethodOrMemberIndexExpandMultiOutput {
                    identity,
                    fallback_policy,
                    specs,
                    out_count: output_count,
                },
                call,
            );
            return Ok(());
        }
        let argc = call.args.len().saturating_sub(1);
        self.emit_call(
            Instr::CallMethodOrMemberIndexMulti {
                identity,
                fallback_policy,
                arg_count: argc,
                out_count: output_count,
            },
            call,
        );
        Ok(())
    }

    pub(super) fn mir_call_arg_specs(
        &self,
        args: &[MirCallArg],
    ) -> Result<(Vec<ArgumentSpec>, bool), CompileError> {
        let mut has_expansion = false;
        let specs = args
            .iter()
            .map(|arg| {
                Ok(match arg {
                    MirCallArg::Single(_) => ArgumentSpec::Single,
                    MirCallArg::Expansion(source) => {
                        has_expansion = true;
                        ArgumentSpec::Expansion(match source {
                            runmat_mir::MirExpansionSource::SubscriptChain(_) => {
                                return Err(self.compile_error(
                                "subscript-chain expansions must be captured before call lowering",
                            ));
                            }
                            runmat_mir::MirExpansionSource::CellContents { indexing, .. } => {
                                ArgumentExpansionSpec::CellContents {
                                    num_indices: if indexing.cell_expand_all {
                                        0
                                    } else {
                                        indexing.components.len()
                                    },
                                    expand_all: indexing.cell_expand_all,
                                }
                            }
                            runmat_mir::MirExpansionSource::ReturnedOutputs(_) => {
                                ArgumentExpansionSpec::ReturnedOutputs
                            }
                            runmat_mir::MirExpansionSource::Member { member, .. } => {
                                ArgumentExpansionSpec::Member(member.clone())
                            }
                            runmat_mir::MirExpansionSource::DynamicMember { .. } => {
                                ArgumentExpansionSpec::DynamicMember
                            }
                        })
                    }
                    MirCallArg::CapturedSequence(slot) => {
                        has_expansion = true;
                        ArgumentSpec::CapturedSequence { slot: slot.0 }
                    }
                })
            })
            .collect::<Result<Vec<_>, CompileError>>()?;
        Ok((specs, has_expansion))
    }

    pub(super) fn compile_mir_call_arg(&mut self, arg: &MirCallArg) -> Result<(), CompileError> {
        match arg {
            MirCallArg::Single(operand) => self.compile_mir_operand(operand),
            MirCallArg::Expansion(source) => match source {
                runmat_mir::MirExpansionSource::SubscriptChain(_) => Err(self.compile_error(
                    "subscript-chain expansions must be captured before call lowering",
                )),
                runmat_mir::MirExpansionSource::CellContents { base, indexing } => {
                    self.compile_mir_operand(base)?;
                    self.compile_mir_cell_selector_operands(indexing)?;
                    Ok(())
                }
                runmat_mir::MirExpansionSource::ReturnedOutputs(base)
                | runmat_mir::MirExpansionSource::Member { base, .. } => {
                    self.compile_mir_operand(base)
                }
                runmat_mir::MirExpansionSource::DynamicMember { base, member } => {
                    self.compile_mir_operand(base)?;
                    self.compile_mir_operand(member)
                }
            },
            MirCallArg::CapturedSequence(_) => Ok(()),
        }
    }

    fn mir_builtin_call_name(
        &self,
        builtin: &runmat_hir::BuiltinId,
    ) -> Result<String, CompileError> {
        let candidate = builtin.0.clone();
        if is_vm_intrinsic_builtin(&candidate) {
            return Ok(candidate);
        }
        if runmat_builtins::builtin_name_is_known(&candidate) {
            return Ok(candidate);
        }
        Err(CompileError::new(format!("unknown builtin id {candidate}"))
            .with_identifier(IDENT_MIR_BUILTIN_UNKNOWN))
    }

    fn compile_mir_aggregate(
        &mut self,
        kind: &MirAggregateKind,
        row_lengths: &[usize],
        elements: &[runmat_mir::MirAggregateElement],
    ) -> Result<(), CompileError> {
        let Some(element_count) = row_lengths
            .iter()
            .try_fold(0usize, |total, length| total.checked_add(*length))
        else {
            return Err(self
                .compile_error("MIR aggregate row element count overflows the platform")
                .with_identifier(IDENT_MIR_AGGREGATE_SHAPE_INVALID));
        };
        if element_count != elements.len() {
            return Err(self
                .compile_error("MIR aggregate shape does not match aggregate element count")
                .with_identifier(IDENT_MIR_AGGREGATE_SHAPE_INVALID));
        }
        let rows = row_lengths.len();
        let columns = row_lengths.first().copied().unwrap_or(0);
        let rectangular_columns = row_lengths
            .iter()
            .all(|candidate| *candidate == columns)
            .then_some(columns);

        let captured_sequence = elements.iter().any(|element| {
            matches!(
                element,
                runmat_mir::MirAggregateElement::CapturedSequence(_)
            )
        });
        let dynamic_concat = matches!(kind, MirAggregateKind::Tensor)
            && (self.mir_aggregate_needs_dynamic_concat(elements) || rectangular_columns.is_none());
        if captured_sequence || dynamic_concat {
            let specs = elements
                .iter()
                .map(|element| match element {
                    runmat_mir::MirAggregateElement::Single(operand) => {
                        self.compile_mir_operand(operand)?;
                        Ok(crate::bytecode::AggregateElementSpec::Single)
                    }
                    runmat_mir::MirAggregateElement::CapturedSequence(sequence) => {
                        Ok(crate::bytecode::AggregateElementSpec::CapturedSequence {
                            slot: sequence.0,
                        })
                    }
                })
                .collect::<Result<Vec<_>, CompileError>>()?;
            self.emit(match kind {
                MirAggregateKind::Tensor => Instr::CreateMatrixFromSequences {
                    rows,
                    row_lengths: row_lengths.to_vec(),
                    elements: specs,
                },
                MirAggregateKind::Cell => Instr::CreateCellFromSequences {
                    rows,
                    row_lengths: row_lengths.to_vec(),
                    elements: specs,
                },
            });
            return Ok(());
        }

        match kind {
            MirAggregateKind::Tensor => {
                for element in elements {
                    self.compile_mir_aggregate_element(element)?;
                }
                self.emit(Instr::CreateMatrix(rows, rectangular_columns.unwrap_or(0)));
            }
            MirAggregateKind::Cell => {
                let Some(columns) = rectangular_columns else {
                    return Err(self
                        .compile_error("cell literal rows realize different widths")
                        .with_identifier(IDENT_MIR_AGGREGATE_SHAPE_INVALID));
                };
                for element in elements {
                    self.compile_mir_aggregate_element(element)?;
                }
                self.emit(Instr::CreateCell2D(rows, columns));
            }
        };
        Ok(())
    }

    fn compile_mir_aggregate_element(
        &mut self,
        element: &runmat_mir::MirAggregateElement,
    ) -> Result<(), CompileError> {
        match element {
            runmat_mir::MirAggregateElement::Single(operand) => self.compile_mir_operand(operand),
            runmat_mir::MirAggregateElement::CapturedSequence(_) => Ok(()),
        }
    }

    fn compile_mir_struct_literal(
        &mut self,
        fields: &[(runmat_hir::MemberName, MirOperand)],
    ) -> Result<(), CompileError> {
        let mut names = Vec::with_capacity(fields.len());
        for (name, value) in fields {
            self.compile_mir_operand(value)?;
            names.push(name.0.clone());
        }
        self.emit(Instr::CreateStructLiteral(names));
        Ok(())
    }

    fn compile_mir_object_literal(
        &mut self,
        class_name: &runmat_hir::QualifiedName,
        fields: &[(runmat_hir::MemberName, MirOperand)],
    ) -> Result<(), CompileError> {
        let class_name =
            runmat_types::ClassIdentity::from_qualified_name(class_name).map_err(|error| {
                self.compile_error(format!("invalid MIR object literal class name: {error}"))
                    .with_identifier(IDENT_MIR_CALL_TARGET_NAME_INVALID)
            })?;
        let mut names = Vec::with_capacity(fields.len());
        for (name, value) in fields {
            self.compile_mir_operand(value)?;
            names.push(name.0.clone());
        }
        self.emit(Instr::CreateObjectLiteral {
            class_name,
            fields: names,
        });
        Ok(())
    }

    fn mir_aggregate_needs_dynamic_concat(
        &mut self,
        elements: &[runmat_mir::MirAggregateElement],
    ) -> bool {
        let Some(body) = self.body.as_ref() else {
            return true;
        };
        self.aggregate_proof
            .get_or_insert_with(|| aggregate_construction::ProofIndex::new(body))
            .needs_dynamic_concat(body, elements)
    }

    fn mir_delete_rhs_is_empty_tensor_literal(&self, value: &MirRvalue) -> bool {
        matches!(
            value,
            MirRvalue::Aggregate {
                kind: MirAggregateKind::Tensor,
                row_lengths,
                elements,
            } if row_lengths.is_empty() && elements.is_empty()
        )
    }

    fn compile_mir_index(
        &mut self,
        base: &MirOperand,
        indexing: &MirIndexing,
    ) -> Result<(), CompileError> {
        if !matches!(
            indexing.result_context,
            IndexResultContext::ReadSingle | IndexResultContext::ReadCommaList
        ) {
            return Err(self
                .compile_error(
                    "MIR index lowering expected ReadSingle/ReadCommaList result context",
                )
                .with_identifier(IDENT_MIR_INDEX_CONTEXT_INVALID));
        }

        if indexing.kind == IndexKind::Brace
            && indexing.result_context == IndexResultContext::ReadCommaList
        {
            let chain = runmat_mir::MirSubscriptChain {
                root: base.clone(),
                steps: vec![runmat_mir::MirSubscriptStep::Index(indexing.clone())],
                sequence_use: runmat_types::SequenceUse::RequireSingle,
                context: runmat_types::ObjectIndexingContext::Expression,
            };
            return self.compile_subscript_chain(&chain, None);
        }

        self.compile_mir_operand(base)?;
        match indexing.kind {
            IndexKind::Paren => self.compile_mir_slice_index(indexing)?,
            IndexKind::Brace => {
                // ReadCommaList returned through the validated sequence path;
                // this remaining ReadSingle branch keeps its scalar cell read.
                self.compile_mir_cell_index_components(indexing, indexing.result_context)?;
                self.emit(Instr::IndexCell {
                    num_indices: indexing.components.len(),
                });
            }
        };
        Ok(())
    }

    fn compile_mir_cell_index_components(
        &mut self,
        indexing: &MirIndexing,
        expected_context: IndexResultContext,
    ) -> Result<(), CompileError> {
        if !mir_indexing_context_matches(indexing.result_context, expected_context) {
            return Err(self
                .compile_error("MIR cell index lowering received mismatched index result context")
                .with_identifier(IDENT_MIR_CELL_INDEX_CONTEXT_INVALID));
        }
        if indexing
            .components
            .iter()
            .any(|component| matches!(component, MirIndexComponent::ContextualExpr(_)))
        {
            self.compile_contextual_index_values(indexing)?;
            return Ok(());
        }
        for component in &indexing.components {
            match component {
                MirIndexComponent::Expr(operand) => {
                    self.compile_mir_operand(operand)?;
                }
                MirIndexComponent::PreparedExpr(region) => {
                    self.compile_mir_prepared_expression_region(region)?;
                }
                _ => {
                    return Err(self
                        .compile_error("MIR cell index lowering expects expression selectors")
                        .with_identifier(IDENT_MIR_CELL_INDEX_PLAN_INVALID))
                }
            }
        }
        Ok(())
    }

    fn compile_mir_slice_index(&mut self, indexing: &MirIndexing) -> Result<(), CompileError> {
        if indexing
            .components
            .iter()
            .any(|component| matches!(component, MirIndexComponent::ContextualExpr(_)))
        {
            let (numeric_count, colon_mask, end_mask) =
                self.compile_contextual_slice_components(indexing)?;
            self.emit(Instr::IndexSlice(
                indexing.components.len(),
                numeric_count,
                colon_mask,
                end_mask,
            ));
            return Ok(());
        }
        match indexing.plan {
            MirIndexPlan::Scalar => {
                if indexing.components.len() > 2 {
                    let (numeric_count, colon_mask, end_mask) =
                        self.compile_mir_slice_components(indexing)?;
                    self.emit(Instr::IndexSlice(
                        indexing.components.len(),
                        numeric_count,
                        colon_mask,
                        end_mask,
                    ));
                } else {
                    self.compile_mir_scalar_index_components(indexing)?;
                    self.emit(Instr::Index(indexing.components.len()));
                }
                Ok(())
            }
            MirIndexPlan::Slice => {
                let (numeric_count, colon_mask, end_mask) =
                    self.compile_mir_slice_components(indexing)?;
                self.emit(Instr::IndexSlice(
                    indexing.components.len(),
                    numeric_count,
                    colon_mask,
                    end_mask,
                ));
                Ok(())
            }
            MirIndexPlan::Cell => Err(self
                .compile_error("MIR paren index lowering received cell index plan")
                .with_identifier(IDENT_MIR_PAREN_CELL_PLAN_INVALID)),
        }
    }

    fn compile_mir_scalar_index_components(
        &mut self,
        indexing: &MirIndexing,
    ) -> Result<(), CompileError> {
        for component in &indexing.components {
            match component {
                MirIndexComponent::Expr(operand) => self.compile_mir_operand(operand)?,
                MirIndexComponent::PreparedExpr(region) => {
                    self.compile_mir_prepared_expression_region(region)?
                }
                MirIndexComponent::Colon
                | MirIndexComponent::ContextualExpr(_)
                | MirIndexComponent::Expansion(_) => {
                    return Err(self
                        .compile_error("scalar index lowering expects expression selectors only")
                        .with_identifier(IDENT_MIR_SCALAR_INDEX_PLAN_INVALID));
                }
            }
        }
        Ok(())
    }

    fn compile_mir_slice_components(
        &mut self,
        indexing: &MirIndexing,
    ) -> Result<(usize, u32, u32), CompileError> {
        let mut colon_mask = 0u32;
        let end_mask = 0u32;
        let mut numeric_count = 0usize;

        for (dim, component) in indexing.components.iter().enumerate() {
            match component {
                MirIndexComponent::Colon => self.set_selector_mask_bit(
                    &mut colon_mask,
                    dim,
                    IDENT_MIR_SLICE_INDEX_PLAN_INVALID,
                    "MIR slice lowering invariant violated: selector dimension exceeds mask width",
                )?,
                MirIndexComponent::Expr(operand) => {
                    self.compile_mir_operand(operand)?;
                    numeric_count += 1;
                }
                MirIndexComponent::PreparedExpr(region) => {
                    self.compile_mir_prepared_expression_region(region)?;
                    numeric_count += 1;
                }
                MirIndexComponent::ContextualExpr(_) => {
                    return Err(self
                        .compile_error("contextual selectors require contextual slice lowering"));
                }
                MirIndexComponent::Expansion(_) => {
                    return Err(self.compile_error(
                        "expanding selectors require ordered subscript-path lowering",
                    ));
                }
            }
        }

        Ok((numeric_count, colon_mask, end_mask))
    }

    fn set_selector_mask_bit(
        &self,
        mask: &mut u32,
        dim: usize,
        identifier: &'static str,
        message: &str,
    ) -> Result<(), CompileError> {
        if dim >= u32::BITS as usize {
            return Err(self.compile_error(message).with_identifier(identifier));
        }
        *mask |= 1u32 << dim;
        Ok(())
    }

    fn compile_mir_operand(&mut self, operand: &MirOperand) -> Result<(), CompileError> {
        match operand {
            MirOperand::Local(local) => {
                let slot = self.mir_local_slot(*local)?;
                self.emit(Instr::LoadVar(slot));
                Ok(())
            }
            MirOperand::Constant(MirConstant::Number(value)) => {
                let value = value.parse().map_err(|_| {
                    self.compile_error(format!("invalid number literal {value:?}"))
                        .with_identifier(IDENT_MIR_NUMBER_LITERAL_INVALID)
                })?;
                self.emit(Instr::LoadConst(value));
                Ok(())
            }
            MirOperand::Constant(MirConstant::ImaginaryNumber(value)) => {
                let value = value.parse().map_err(|_| {
                    self.compile_error(format!("invalid imaginary number literal {value:?}"))
                        .with_identifier(IDENT_MIR_NUMBER_LITERAL_INVALID)
                })?;
                self.emit(Instr::LoadComplex(0.0, value));
                Ok(())
            }
            MirOperand::Constant(MirConstant::IntegerLiteral(value)) => {
                self.emit(Instr::LoadInt(runmat_value::IntValue::from(value)));
                Ok(())
            }
            MirOperand::Constant(MirConstant::String(value)) => {
                emit_string_literal(self, &value.0);
                Ok(())
            }
            MirOperand::Constant(MirConstant::Bool(value)) => {
                self.emit(Instr::LoadBool(*value));
                Ok(())
            }
            MirOperand::Constant(MirConstant::Symbol(name)) => {
                let name = &name.0;
                let constant =
                    runmat_runtime::builtin::builtin_constant_value(name).ok_or_else(|| {
                        self.compile_error(format!("unknown constant {name}"))
                            .with_identifier(IDENT_MIR_CONSTANT_UNKNOWN)
                    })?;
                match &constant {
                    runmat_value::Value::Num(value) => self.emit(Instr::LoadConst(*value)),
                    runmat_value::Value::Complex(re, im) => self.emit(Instr::LoadComplex(*re, *im)),
                    runmat_value::Value::Bool(value) => self.emit(Instr::LoadBool(*value)),
                    _ => {
                        return Err(self.compile_error(format!(
                            "constant {name} is not supported in primary MIR lowering yet"
                        )));
                    }
                };
                Ok(())
            }
            MirOperand::FunctionHandle(target) => self.compile_mir_function_handle(target),
            MirOperand::Constant(MirConstant::EmptyArray) => {
                self.emit(Instr::CreateMatrix(0, 0));
                Ok(())
            }
        }
    }

    fn compile_mir_function_handle(
        &mut self,
        target: &CallableIdentity,
    ) -> Result<(), CompileError> {
        match target {
            CallableIdentity::Method(runmat_hir::MethodId(name)) => {
                let trimmed = name.trim();
                if trimmed.is_empty() {
                    return Err(self
                        .compile_error(format!(
                            "missing runtime name for function handle target {target:?}"
                        ))
                        .with_identifier(IDENT_MIR_FUNCTION_HANDLE_NAME_MISSING));
                }
                self.emit(Instr::CreateMethodFunctionHandle(trimmed.to_string()));
                Ok(())
            }
            CallableIdentity::Builtin(_)
            | CallableIdentity::DynamicName(_)
            | CallableIdentity::ExternalName(_)
            | CallableIdentity::Imported(_) => {
                let name = self.mir_runtime_name_callee(target).ok_or_else(|| {
                    self.compile_error(format!(
                        "missing runtime name for function handle target {target:?}"
                    ))
                    .with_identifier(IDENT_MIR_FUNCTION_HANDLE_NAME_MISSING)
                })?;
                if matches!(
                    target,
                    CallableIdentity::ExternalName(_) | CallableIdentity::Imported(_)
                ) {
                    self.emit(Instr::CreateExternalFunctionHandle(name));
                } else {
                    self.emit(Instr::CreateFunctionHandle(name));
                }
                Ok(())
            }
            CallableIdentity::AnonymousFunction(function) => {
                let (captures, display_name, source_role) = self
                    .layout
                    .as_ref()
                    .and_then(|layout| layout.functions.get(function))
                    .ok_or_else(|| {
                        self.compile_error(format!(
                            "missing VM layout for function handle target {function:?}"
                        ))
                    })
                    .map(|layout| {
                        (
                            layout.captures.clone(),
                            layout.display_name.clone(),
                            layout.source_role,
                        )
                    })?;
                self.emit_closure_captures(&captures, source_role)?;
                self.emit(Instr::CreateSemanticClosure(
                    *function,
                    display_name,
                    captures.len(),
                    source_role,
                ));
                Ok(())
            }
            CallableIdentity::ExternalFunction {
                function,
                display_name,
            } => {
                self.emit(Instr::CreateExternalBoundFunctionHandle(
                    *function,
                    display_name.clone(),
                    runmat_types::FunctionSourceRole::Unknown,
                ));
                Ok(())
            }
            CallableIdentity::BoundFunction(function) => {
                let Some((captures, display_name, source_role)) = self
                    .layout
                    .as_ref()
                    .and_then(|layout| layout.functions.get(function))
                    .map(|layout| {
                        (
                            layout.captures.clone(),
                            layout.display_name.clone(),
                            layout.source_role,
                        )
                    })
                else {
                    // External semantic function identities may not have a local VM layout in the
                    // current compilation unit. Keep the identity and emit a simple semantic handle.
                    self.emit(Instr::CreateBoundFunctionHandle(
                        *function,
                        format!("bound_function_{}", function.0),
                        runmat_types::FunctionSourceRole::Unknown,
                    ));
                    return Ok(());
                };
                if source_role == runmat_types::FunctionSourceRole::Nested
                    && !self.function.is_some_and(|caller| {
                        self.layout.as_ref().is_some_and(|layout| {
                            nested_visibility_distance(layout, caller, *function).is_some()
                        })
                    })
                {
                    return Err(self.compile_error(
                        "nested function handle is outside the caller's lexical scope",
                    ));
                }
                // A capture-free nested handle still retains this particular
                // lexical activation. Only non-nested handles can discard it.
                if captures.is_empty() && source_role != runmat_types::FunctionSourceRole::Nested {
                    self.emit(Instr::CreateBoundFunctionHandle(
                        *function,
                        display_name,
                        source_role,
                    ));
                    return Ok(());
                }
                self.emit_closure_captures(&captures, source_role)?;
                self.emit(Instr::CreateSemanticClosure(
                    *function,
                    display_name,
                    captures.len(),
                    source_role,
                ));
                Ok(())
            }
        }
    }

    fn emit_closure_captures(
        &mut self,
        captures: &[crate::layout::VmCaptureSlot],
        source_role: runmat_types::FunctionSourceRole,
    ) -> Result<(), CompileError> {
        for capture in captures {
            if source_role == runmat_types::FunctionSourceRole::Nested || capture.environment_only {
                // Preserve the capture ABI without reading an unassigned cell.
                // Nested calls read the retained activation at invocation time.
                self.emit(Instr::LoadConst(0.0));
            } else {
                let slot = self.binding_slot(capture.binding)?;
                self.emit(Instr::LoadVar(slot));
            }
        }
        Ok(())
    }

    fn semantic_capture_slots_for_call(
        &self,
        target_function: FunctionId,
        captures: &[crate::layout::VmCaptureSlot],
    ) -> Result<Option<Vec<usize>>, CompileError> {
        if let Some(layout) = self.layout.as_ref().and_then(|layout| {
            layout.functions.get(&target_function).and_then(|target| {
                (target.source_role == runmat_types::FunctionSourceRole::Nested).then_some(layout)
            })
        }) {
            let current = self
                .function
                .ok_or_else(|| self.compile_error("nested call has no lexical caller"))?;
            if nested_visibility_distance(layout, current, target_function).is_none() {
                return Err(
                    self.compile_error("nested function is outside the caller's lexical scope")
                );
            }
            return captures
                .iter()
                .map(|capture| self.binding_slot(capture.binding))
                .collect::<Result<Vec<_>, _>>()
                .map(Some);
        }
        if captures.is_empty() {
            return Ok(None);
        }

        let current_function = self
            .function
            .ok_or_else(|| self.compile_error("compiler missing selected function"))?;
        let captures_are_parent_to_child = captures
            .iter()
            .all(|capture| capture.from_function == current_function);
        let captures_are_self_recursive = target_function == current_function;
        if !captures_are_parent_to_child && !captures_are_self_recursive {
            return Ok(None);
        }

        captures
            .iter()
            .map(|capture| self.binding_slot(capture.binding))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    fn mir_place_slot(&self, place: &MirPlace) -> Result<usize, CompileError> {
        match place {
            MirPlace::Local(local) => self.mir_local_slot(*local),
            MirPlace::Binding(binding) => self.binding_slot(*binding),
            _ => Err(CompileError::new(format!(
                "expected local or binding place for slot lookup, got {place:?}",
            ))),
        }
    }

    fn mir_local_slot(&self, local: runmat_mir::MirLocalId) -> Result<usize, CompileError> {
        let function = self
            .function
            .ok_or_else(|| CompileError::new("compiler missing selected function"))?;
        self.layout
            .as_ref()
            .and_then(|layout| layout.functions.get(&function))
            .and_then(|layout| layout.mir_local_slots.get(&local))
            .map(|slot| slot.0)
            .ok_or_else(|| CompileError::new(format!("missing VM slot for MIR local {local:?}")))
    }

    fn binding_slot(&self, binding: BindingId) -> Result<usize, CompileError> {
        let function = self
            .function
            .ok_or_else(|| CompileError::new("compiler missing selected function"))?;
        self.layout
            .as_ref()
            .and_then(|layout| layout.functions.get(&function))
            .and_then(|layout| layout.binding_slots.get(&binding))
            .map(|slot| slot.0)
            .ok_or_else(|| CompileError::new(format!("missing VM slot for binding {binding:?}")))
    }

    fn ensure_var(&mut self, id: usize) {
        if id + 1 > self.var_count {
            self.var_count = id + 1;
        }
        while self.var_types.len() <= id {
            self.var_types.push(Type::Unknown);
        }
    }

    pub(crate) fn alloc_temp(&mut self) -> usize {
        let id = self.var_count;
        self.var_count += 1;
        if self.var_types.len() <= id {
            self.var_types.push(Type::Unknown);
        }
        id
    }

    pub fn emit(&mut self, instr: Instr) -> usize {
        let receiver_access = match &instr {
            Instr::LoadVar(slot)
            | Instr::LoadLocal(slot)
            | Instr::LoadVarForIndexAssignment(slot)
            | Instr::LoadVarForCellAssignment(slot)
            | Instr::LoadVarForStructAssignment(slot)
            | Instr::BeginFixedAssignment {
                root_slot: slot, ..
            }
            | Instr::BeginSequenceOutputTarget {
                root_slot: slot, ..
            }
            | Instr::PrepareMemberSequenceOutputTarget {
                root_slot: slot, ..
            }
            | Instr::PrepareMemberDynamicSequenceOutputTarget {
                root_slot: slot, ..
            }
            | Instr::PrepareIndexedMemberSequenceOutputTarget {
                root_slot: slot, ..
            }
            | Instr::PrepareIndexedMemberDynamicSequenceOutputTarget {
                root_slot: slot, ..
            }
            | Instr::PrepareCellContentsSequenceOutputTarget {
                root_slot: slot, ..
            } => Some(*slot),
            _ => None,
        };
        if self
            .frozen_initializer
            .as_ref()
            .is_some_and(|frame| receiver_access == Some(frame.receiver))
        {
            self.ensure_frozen_initializer();
        }
        self.emit_raw(instr)
    }

    fn emit_raw(&mut self, instr: Instr) -> usize {
        match &instr {
            Instr::LoadVar(id)
            | Instr::LoadVarForIndexAssignment(id)
            | Instr::LoadVarForCellAssignment(id)
            | Instr::LoadVarForStructAssignment(id)
            | Instr::StoreVar(id) => self.ensure_var(*id),
            _ => {}
        }
        let pc = self.instructions.len();
        self.instructions.push(instr);
        self.catch_scopes.push(self.current_catch_scope);
        let span = self.current_span.unwrap_or_default();
        self.instr_spans.push(span);
        self.call_arg_spans.push(None);
        pc
    }

    fn emit_call(&mut self, instr: Instr, call: &MirCall) -> usize {
        let pc = self.emit(instr);
        self.call_arg_spans[pc] = Some(call.arg_spans.clone());
        pc
    }

    pub fn patch(&mut self, idx: usize, instr: Instr) {
        self.instructions[idx] = instr;
    }

    pub(crate) fn compile_error(&self, message: impl Into<String>) -> CompileError {
        let mut err = CompileError::new(message);
        if let Some(span) = self.current_span {
            err = err.with_span(span);
        }
        if let Some(source) = self.source {
            err = err.with_source(source);
        }
        err
    }
}

/// A nested definition is visible from its parent and every frame below that
/// parent, including sibling nested functions. A cousin in another branch is
/// not below the target's parent and therefore cannot call it or form `@`.
fn nested_visibility_distance(
    layout: &VmAssemblyLayout,
    caller: FunctionId,
    target: FunctionId,
) -> Option<usize> {
    let parent = layout.functions.get(&target)?.parent?;
    let mut frame = Some(caller);
    for distance in 0..layout.functions.len() {
        let current = frame?;
        if current == parent {
            return Some(distance);
        }
        frame = layout.functions.get(&current)?.parent;
    }
    None
}

fn emit_string_literal(compiler: &mut Compiler, value: &str) {
    let literal = runmat_hir::StringLiteral(value.to_string());
    let text = literal.runtime_text();
    if literal.is_character_row() {
        compiler.emit(Instr::LoadCharRow(text));
    } else {
        compiler.emit(Instr::LoadString(text));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{
        VmAssemblyLayout, VmFrameAbi, VmFunctionLayout, VmSlotId, VmStorageBinding,
    };
    use runmat_hir::{FunctionAbi, FunctionId};
    use runmat_mir::{BasicBlock, BasicBlockId, MirLocal, MirLocalId, MirLocalKind, MirTerminator};
    use runmat_value::Value;

    fn empty_function_abi() -> FunctionAbi {
        FunctionAbi {
            fixed_inputs: Vec::new(),
            varargin: None,
            fixed_outputs: Vec::new(),
            varargout: None,
            implicit_nargin: None,
            implicit_nargout: None,
            ordered_inputs: None,
        }
    }

    fn compiler_with_local_assignments(assignments: Vec<MirRvalue>) -> Compiler {
        compiler_with_assignments(
            assignments
                .into_iter()
                .map(|value| (MirLocalId(0), value))
                .collect(),
        )
    }

    fn compiler_with_assignments(assignments: Vec<(MirLocalId, MirRvalue)>) -> Compiler {
        let function = FunctionId(0);
        let target_local = MirLocalId(0);
        let mut mir_local_slots = HashMap::new();
        let mut locals = Vec::new();
        for local in assignments
            .iter()
            .map(|(local, _)| *local)
            .chain(std::iter::once(target_local))
        {
            if mir_local_slots.contains_key(&local) {
                continue;
            }
            let slot = VmSlotId(7 + local.0);
            mir_local_slots.insert(local, slot);
            locals.push(MirLocal {
                id: local,
                binding: None,
                kind: MirLocalKind::Temporary,
                span: runmat_hir::Span::default(),
            });
        }
        let local_count = mir_local_slots
            .values()
            .map(|slot| slot.0 + 1)
            .max()
            .unwrap_or(0);
        let mut functions = HashMap::new();
        functions.insert(
            function,
            VmFunctionLayout {
                function,
                parent: None,
                display_name: "test".into(),
                source_role: runmat_types::FunctionSourceRole::Unknown,
                private_owner_scope: String::new(),
                frame_abi: VmFrameAbi {
                    fixed_inputs: Vec::new(),
                    varargin: None,
                    fixed_outputs: Vec::new(),
                    varargout: None,
                    implicit_nargin: None,
                    implicit_nargout: None,
                },
                binding_slots: HashMap::new(),
                mir_local_slots,
                captures: Vec::new(),
                local_count,
                resume_points: std::collections::BTreeMap::new(),
            },
        );
        let span = runmat_hir::Span::default();
        let statements = assignments
            .into_iter()
            .map(|(local, value)| MirStmt {
                kind: MirStmtKind::Assign {
                    place: MirPlace::Local(local),
                    value,
                },
                span,
            })
            .collect();
        Compiler {
            instructions: Vec::new(),
            catch_scopes: Vec::new(),
            instr_spans: Vec::new(),
            call_arg_spans: Vec::new(),
            var_count: local_count,
            imports: Vec::new(),
            var_types: vec![Type::Unknown; local_count],
            layout: Some(VmAssemblyLayout {
                functions,
                entrypoints: HashMap::new(),
                storage_bindings: HashMap::<BindingId, VmStorageBinding>::new(),
            }),
            function: Some(function),
            source: None,
            body: Some(MirBody {
                catch_scopes: Default::default(),
                function,
                abi: empty_function_abi(),
                locals,
                blocks: vec![BasicBlock {
                    id: BasicBlockId(0),
                    statements,
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Vec::new()),
                        span,
                    },
                }],
            }),
            aggregate_proof: None,
            class_registrations: Vec::new(),
            current_span: None,
            current_catch_scope: None,
            pending_place_mutation: None,
            index_end_context: None,
            frozen_initializer: None,
        }
    }

    #[test]
    fn active_mir_compile_error_keeps_function_source_owner() {
        let mut compiler = compiler_with_local_assignments(Vec::new());
        compiler.source = Some(runmat_types::ProgramSourceId(7));
        compiler.current_span = Some(runmat_hir::Span { start: 4, end: 9 });
        let error = compiler.compile_error("source-owned failure");
        assert_eq!(error.source, Some(runmat_types::ProgramSourceId(7)));
        assert_eq!(error.span, compiler.current_span);
    }

    #[test]
    fn typed_parallel_multi_outputs_are_stored_without_scalar_unpacking() {
        let operand = MirOperand::Constant(MirConstant::Number("1".into()));
        let values = [
            MirRvalue::Distributed(runmat_mir::parallel::MirDistributedOp::GlobalIndices {
                value: operand.clone(),
                dimension: operand.clone(),
                lab: None,
                requested_outputs: 2,
            }),
            MirRvalue::Collective(runmat_mir::parallel::MirCollectiveOp::Receive {
                id: runmat_types::CollectiveId {
                    region: runmat_types::ParallelRegionId(runmat_types::RegionId {
                        function: runmat_types::ProgramFunctionId(0),
                        ordinal: 0,
                    }),
                    ordinal: 0,
                },
                source: None,
                tag: None,
                requested_outputs: 2,
            }),
        ];
        for value in values {
            let mut compiler = compiler_with_assignments(vec![
                (MirLocalId(0), MirRvalue::Use(operand.clone())),
                (MirLocalId(1), MirRvalue::Use(operand.clone())),
            ]);
            let targets = runmat_mir::MirOutputTargetList {
                targets: vec![
                    MirOutputTarget::Place(MirPlace::Local(MirLocalId(0))),
                    MirOutputTarget::Place(MirPlace::Local(MirLocalId(1))),
                ],
                requested_outputs: RequestedOutputCount::Exactly(2),
            };
            compiler.compile_mir_multi_assign(&targets, &value).unwrap();
            assert!(!compiler
                .instructions
                .iter()
                .any(|instruction| matches!(instruction, Instr::Unpack(_))));
            assert!(matches!(
                compiler.instructions.as_slice(),
                [.., Instr::StoreVar(8), Instr::StoreVar(7)]
            ));

            let mismatched_targets = runmat_mir::MirOutputTargetList {
                targets: vec![MirOutputTarget::Discard],
                requested_outputs: RequestedOutputCount::One,
            };
            let before = compiler.instructions.len();
            assert!(compiler
                .compile_mir_multi_assign(&mismatched_targets, &value)
                .is_err());
            assert_eq!(compiler.instructions.len(), before);
        }
    }

    #[test]
    fn compiler_records_exact_empty_stack_mir_resume_boundaries() {
        let mut compiler = compiler_with_local_assignments(vec![MirRvalue::Use(
            MirOperand::Constant(MirConstant::Number("1".into())),
        )]);
        compiler.compile().unwrap();
        let points = &compiler
            .layout
            .as_ref()
            .unwrap()
            .functions
            .get(&FunctionId(0))
            .unwrap()
            .resume_points;
        assert_eq!(
            points.get(&runmat_types::ProgramPointId {
                function: runmat_types::ProgramFunctionId(0),
                block: 0,
                position: 0,
            }),
            Some(&0)
        );
        let terminator = points
            .get(&runmat_types::ProgramPointId {
                function: runmat_types::ProgramFunctionId(0),
                block: 0,
                position: 1,
            })
            .copied()
            .unwrap();
        assert!(terminator > 0);
        assert!(terminator <= compiler.instructions.len());
    }

    #[test]
    fn hir_class_registration_retains_typed_event_declarations() {
        let ast = runmat_parser::parse(
            "classdef EventVmSource < handle\n events(NotifyAccess=protected)\n Changed\n end\nend",
        )
        .unwrap();
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .unwrap()
            .assembly;
        let mir = runmat_mir::lowering::lower_assembly(&hir).expect("lower MIR");
        let registrations = hir_class_registrations(&hir, &mir);
        assert_eq!(registrations.len(), 1);
        assert_eq!(registrations[0].events.len(), 1);
        assert_eq!(registrations[0].events[0].name.0, "Changed");
        assert_eq!(
            registrations[0].events[0].attributes.notify_access,
            runmat_types::EventAccess::Protected
        );
    }

    #[test]
    fn staged_authored_parallel_plugin_retains_both_framework_owners() {
        use runmat_types::standard::{UNIT_TEST_PARALLELIZABLE, UNIT_TEST_RUNNER_PLUGIN};

        let source = r#"
plugin = StagedParallelPlugin();
runnerPlugin = isa(plugin, 'matlab.unittest.plugins.TestRunnerPlugin');
parallelInterface = isa(plugin, 'matlab.unittest.plugins.Parallelizable');
supports = plugin.supportsParallel();
classdef StagedParallelPlugin < matlab.unittest.plugins.TestRunnerPlugin & matlab.unittest.plugins.Parallelizable
    properties
        Allow = true
    end
    methods
        function plugin = StagedParallelPlugin()
            plugin.Allow = true;
        end
        function tf = supportsParallel(plugin)
            tf = plugin.Allow;
        end
    end
    methods (Access=protected)
        function runTestSuite(plugin, data)
            runTestSuite@matlab.unittest.plugins.TestRunnerPlugin(plugin, data);
        end
    end
end
"#;
        // Multiple inheritance is MATLAB syntax: the ordinary parse accepts it.
        let ast = runmat_parser::parse(source).unwrap();
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .unwrap()
            .assembly;
        let mir = runmat_mir::lowering::lower_assembly(&hir).unwrap();
        let entry = hir.entrypoints[0].id;
        let bytecode = crate::bytecode::compile(&hir, &mir, entry).unwrap();
        assert_eq!(
            bytecode.artifact_revision,
            crate::InstructionWireRevision::DirectSuperclasses
        );
        assert_eq!(
            bytecode.function_registry.artifact_revision,
            bytecode.artifact_revision
        );
        let declaration = bytecode
            .instructions
            .iter()
            .find(|instruction| matches!(instruction, Instr::RegisterClass { .. }))
            .unwrap();
        let parent_order = [
            UNIT_TEST_RUNNER_PLUGIN.owned(),
            UNIT_TEST_PARALLELIZABLE.owned(),
        ];
        assert_eq!(
            declaration.class_parents().unwrap().0,
            parent_order.as_slice()
        );
        let registration = || {
            crate::interpreter::dispatch::checked_class_registration(
                crate::object::class_def::ClassRegistration::from_instruction(declaration)
                    .unwrap()
                    .unwrap(),
            )
            .unwrap()
        };
        let runtime = runmat_runtime::context::RuntimeContext::new(std::rc::Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        let selected =
            runmat_runtime::class_registry::prepare_selected_class_projection(vec![registration()])
                .unwrap();
        let identity = runmat_types::ClassIdentity::from("StagedParallelPlugin");
        let facts = selected.receiver_declarations(&identity).unwrap();
        assert!(facts.is_handle_class());
        for parent in parent_order {
            assert!(facts.inherits_from(&identity, &parent));
        }
        assert_eq!(
            facts
                .method(&runmat_types::MethodName::from("supportsParallel"))
                .unwrap()
                .owner
                .declaring_class,
            identity,
        );
        let around_suite = facts
            .method(&runmat_types::MethodName::from("runTestSuite"))
            .unwrap();
        assert_eq!(around_suite.owner.declaring_class, identity);
        assert_eq!(around_suite.access, runmat_types::MemberAccess::Protected);
        // Install the checked framework declarations in the same invocation
        // before entering its fresh compiled method registry. The interpreter
        // binds function bodies during entry; a projection built before that
        // entry is not executable method authority.
        runmat_runtime::class_registry::register_checked_classes(vec![registration()]).unwrap();
        let values = futures::executor::block_on(crate::interpret(&bytecode))
            .expect("execute the authored plugin");
        let exports = &bytecode.layout.as_ref().unwrap().entrypoints[&entry].exports;
        for name in ["runnerPlugin", "parallelInterface", "supports"] {
            let slot = exports
                .iter()
                .find(|export| export.name == name)
                .unwrap()
                .slot;
            assert_eq!(values[slot.0], runmat_value::Value::Bool(true), "{name}");
        }
    }

    #[test]
    fn selected_display_visibility_survives_class_instruction_projection() {
        let project = |source: &str| {
            let ast = runmat_parser::parse(source).unwrap();
            let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
                .unwrap()
                .assembly;
            let view = hir.classes[0].declaration.display_declaration();
            let public = view
                .declared_properties()
                .next()
                .unwrap()
                .has_public_nonhidden_get();
            let mir = runmat_mir::lowering::lower_assembly(&hir).unwrap();
            let instruction = hir_class_registrations(&hir, &mir)
                .into_iter()
                .next()
                .unwrap()
                .into_instruction();
            (public, instruction)
        };
        let (public, public_instruction) =
            project("classdef VisibilitySource\n properties\n Zebra = 1\n Alpha = 2\n end\n end");
        let (hidden, hidden_instruction) = project(
            "classdef VisibilitySource\n properties(Hidden)\n Zebra = 1\n Alpha = 2\n end\n end",
        );
        assert!(public);
        assert!(!hidden);
        assert_ne!(public_instruction, hidden_instruction);
        let register = |instruction: Instr| {
            crate::interpreter::dispatch::checked_class_registration(
                crate::object::class_def::ClassRegistration::from_instruction(&instruction)
                    .expect("checked class instruction")
                    .expect("class instruction"),
            )
            .unwrap()
        };
        let (_, constant_instruction) = project(concat!(
            "classdef ConstantDisplaySource\n properties (Constant)\n",
            " Numeric = 37.5\n Logical = true\n Text = \"frozen\"\n",
            " Quoted = \"say \"\"hi\"\"\"\n Characters = 'don''t'\n",
            " Unsupported = 1e308 * 1e308\n end\n",
            " properties (Constant, Hidden)\n Hidden = 17.5\n end\n end",
        ));
        let public_registration = register(public_instruction.clone());
        for (attribute, hidden) in [
            ("Hidden", true),
            ("Hidden=false", false),
            ("~Hidden", false),
        ] {
            let (_, instruction) = project(&format!(
                "classdef ({attribute}) VisibilitySource\n properties\n Value = 1\n end\n \
                 methods({attribute})\n function out = method(obj)\n out = obj.Value;\n end\n end\n \
                 methods({attribute}, Access=protected)\n function obj = VisibilitySource()\n \
                 obj.Value = 2;\n end\n end\n end"
            ));
            assert!(crate::bytecode::program::same_class_registration(
                &instruction,
                &instruction
            ));
            let mut different = instruction.clone();
            let Instr::RegisterClass { display, .. } = &mut different else {
                unreachable!()
            };
            display.as_mut().unwrap().is_hidden = Some(!hidden);
            assert!(!crate::bytecode::program::same_class_registration(
                &instruction,
                &different
            ));
            let runtime = runmat_runtime::context::RuntimeContext::new(std::rc::Rc::new(
                runmat_runtime::execution::RuntimeExecutionService::new(),
            ));
            let _entry = runtime.enter();
            let registration = register(instruction);
            let expected = Some(runmat_types::DisplayAttributeFacts {
                is_hidden: Some(hidden),
                is_abstract: Some(false),
            });
            assert_eq!(registration.class.display, expected);
            assert_eq!(
                registration.class.methods.get("method").unwrap().display,
                expected
            );
            let constructor = registration.class.methods.get("VisibilitySource").unwrap();
            assert_eq!(constructor.display, expected);
            assert_eq!(constructor.role, runmat_types::ClassMethodRole::Constructor);
            assert_eq!(constructor.access, runmat_types::MemberAccess::Protected);
            let selected = runmat_runtime::class_registry::prepare_selected_class_projection(vec![
                registration,
            ])
            .unwrap();
            let retained = selected
                .receiver_declarations(&"VisibilitySource".into())
                .unwrap();
            let retained_class = retained
                .class_declarations()
                .get("VisibilitySource")
                .unwrap();
            assert_eq!(retained_class.display, expected);
            assert_eq!(retained.methods().get("method").unwrap().display, expected);
            let constructor = retained_class.constructor.declaration().unwrap();
            assert_eq!(constructor.display, expected);
            assert_eq!(
                constructor.owner.role,
                runmat_types::ClassMethodRole::Constructor
            );
            assert_eq!(constructor.access, runmat_types::MemberAccess::Protected);
            assert!(!retained.methods().contains_key("VisibilitySource"));
            if hidden {
                let mut omitted = different.clone();
                let Instr::RegisterClass { methods, .. } = &mut omitted else {
                    unreachable!()
                };
                methods
                    .iter_mut()
                    .find(|method| method.role == runmat_types::ClassMethodRole::Constructor)
                    .unwrap()
                    .display = None;
                let selected =
                    runmat_runtime::class_registry::prepare_selected_class_projection(vec![
                        register(omitted),
                    ])
                    .unwrap();
                let retained = selected
                    .receiver_declarations(&"VisibilitySource".into())
                    .unwrap();
                let omitted_constructor = retained.class_declarations()["VisibilitySource"]
                    .constructor
                    .declaration()
                    .unwrap();
                assert_eq!(omitted_constructor.display, None);
                assert_eq!(
                    omitted_constructor.access,
                    runmat_types::MemberAccess::Protected
                );
            }
            let Instr::RegisterClass { methods, .. } = &mut different else {
                unreachable!()
            };
            for method in methods {
                method.display.as_mut().unwrap().is_hidden = Some(!hidden);
            }
            runmat_runtime::class_registry::register_checked_classes(vec![register(different)])
                .unwrap();
            let current =
                runmat_runtime::class_registry::get_class(&"VisibilitySource".into()).unwrap();
            assert_eq!(current.display.unwrap().is_hidden, Some(!hidden));
            assert_eq!(
                current
                    .methods
                    .get("method")
                    .unwrap()
                    .display
                    .unwrap()
                    .is_hidden,
                Some(!hidden)
            );
            assert_eq!(
                current
                    .methods
                    .get("VisibilitySource")
                    .unwrap()
                    .display
                    .unwrap()
                    .is_hidden,
                Some(!hidden)
            );
            assert_eq!(retained_class.display, expected);
            assert_eq!(constructor.display, expected);
            assert_eq!(retained.methods().get("method").unwrap().display, expected);
        }
        for (attribute, expected) in [
            ("Abstract", true),
            ("Abstract=false", false),
            ("~Abstract", false),
        ] {
            let (_, instruction) = project(&format!("classdef (Abstract) AbstractVisibilitySource\n properties({attribute})\n Value\n end\n end"));
            let registration = register(instruction);
            let display = registration
                .class
                .properties
                .get("Value")
                .unwrap()
                .display
                .unwrap();
            assert_eq!(display.is_abstract, Some(expected));
            assert_eq!(display.is_hidden, Some(false));
            let selected = runmat_runtime::class_registry::prepare_selected_class_projection(vec![
                registration,
            ])
            .unwrap();
            assert_eq!(
                selected
                    .receiver_declarations(&"AbstractVisibilitySource".into())
                    .unwrap()
                    .class_declarations()
                    .get("AbstractVisibilitySource")
                    .unwrap()
                    .properties
                    .get("Value")
                    .unwrap()
                    .display
                    .unwrap()
                    .is_abstract,
                Some(expected)
            );
        }
        let identity = public_registration.class.name.clone();
        for (name, declaration_index) in [("Zebra", 0), ("Alpha", 1)] {
            assert_eq!(
                public_registration
                    .class
                    .properties
                    .get(name)
                    .unwrap()
                    .display,
                Some(runmat_types::PropertyDisplayFacts {
                    events: Default::default(),
                    is_transient: false,
                    declaration_index,
                    is_hidden: Some(false),
                    is_abstract: Some(false),
                })
            );
        }
        let runtime = runmat_runtime::context::RuntimeContext::new(std::rc::Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let _entry = runtime.enter();
        let registration = register(constant_instruction);
        assert_eq!(
            registration.class.properties["Characters"].default_value,
            Some(Value::CharArray(runmat_value::CharArray::new_row("don't")))
        );
        let constants =
            runmat_runtime::class_registry::prepare_selected_class_projection(vec![registration])
                .unwrap();
        let constants = constants
            .receiver_declarations(&"ConstantDisplaySource".into())
            .unwrap();
        let constants = &constants.class_declarations()["ConstantDisplaySource"].properties;
        for (name, expected) in [
            ("Numeric", Value::Num(37.5)),
            ("Logical", Value::Bool(true)),
            ("Text", Value::string("frozen")),
            ("Quoted", Value::string("say \"hi\"")),
        ] {
            assert_eq!(
                constants[name].constant.as_ref().unwrap().to_value(),
                expected
            );
        }
        assert!(constants["Unsupported"].constant.is_none());
        assert!(constants["Hidden"].constant.is_none());
        let selected = runmat_runtime::class_registry::prepare_selected_class_projection(vec![
            public_registration,
        ])
        .unwrap();
        let retained = selected.receiver_declarations(&identity).unwrap();
        runmat_runtime::class_registry::register_checked_classes(vec![register(
            hidden_instruction.clone(),
        )])
        .unwrap();
        assert_eq!(
            runmat_runtime::class_registry::get_class(&identity)
                .unwrap()
                .properties
                .get("Zebra")
                .unwrap()
                .display
                .unwrap()
                .is_hidden,
            Some(true)
        );
        assert_eq!(
            retained
                .class_declarations()
                .get(&identity)
                .unwrap()
                .properties
                .get("Zebra")
                .unwrap()
                .display,
            Some(runmat_types::PropertyDisplayFacts {
                events: Default::default(),
                is_transient: false,
                declaration_index: 0,
                is_hidden: Some(false),
                is_abstract: Some(false),
            })
        );
        // Legacy same-revision bytes know vector order but not Hidden. Their
        // projection must not consult the now-visible same-name registry.
        let mut unknown_instruction = public_instruction.clone();
        let Instr::RegisterClass { properties, .. } = &mut unknown_instruction else {
            unreachable!()
        };
        properties[0].is_hidden = None;
        let unknown_registration = register(unknown_instruction);
        let unknown = runmat_runtime::class_registry::prepare_selected_class_projection(vec![
            unknown_registration,
        ])
        .unwrap();
        assert_eq!(
            unknown
                .receiver_declarations(&identity)
                .unwrap()
                .class_declarations()
                .get(&identity)
                .unwrap()
                .properties
                .get("Zebra")
                .unwrap()
                .display
                .unwrap()
                .is_hidden,
            None
        );
        for bad_index in [0, 2] {
            let mut malformed = register(public_instruction.clone());
            malformed
                .class
                .properties
                .get_mut("Alpha")
                .unwrap()
                .display
                .as_mut()
                .unwrap()
                .declaration_index = bad_index;
            let error = runmat_runtime::class_registry::register_checked_classes(vec![malformed])
                .unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:ClassDisplayMetadataInvalid")
            );
            assert_eq!(
                runmat_runtime::class_registry::get_class(&identity)
                    .unwrap()
                    .properties
                    .get("Zebra")
                    .unwrap()
                    .display
                    .unwrap()
                    .is_hidden,
                Some(true)
            );
            let mut malformed_classes = retained.class_declarations().clone();
            malformed_classes
                .get_mut(&identity)
                .unwrap()
                .properties
                .get_mut("Alpha")
                .unwrap()
                .display
                .as_mut()
                .unwrap()
                .declaration_index = bad_index;
            assert!(runmat_value::SelectedReceiverDeclarations::new(
                identity.clone(),
                false,
                vec![identity.clone()],
                malformed_classes,
                retained.owner_methods().clone()
            )
            .is_none());
        }
        let Instr::RegisterClass {
            properties: public_properties,
            ..
        } = public_instruction
        else {
            panic!("class")
        };
        let Instr::RegisterClass {
            properties: hidden_properties,
            ..
        } = hidden_instruction
        else {
            panic!("class")
        };
        assert_eq!(public_properties[0].is_hidden, Some(false));
        assert_eq!(hidden_properties[0].is_hidden, Some(true));
    }
}
