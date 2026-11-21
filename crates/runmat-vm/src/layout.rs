use runmat_hir::{
    BindingId, BindingStorage, EntrypointId, FunctionAbi, FunctionId, HirAssembly,
    WorkspaceExportPolicy, WorkspaceVisibility,
};
use runmat_mir::{MirAssembly, MirLocalId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

mod ordered_inputs;
pub use ordered_inputs::VmOrderedFunctionInputs;

/// Portable schema for serialized [`VmAssemblyLayout`] payloads.
pub const VM_LAYOUT_SCHEMA_VERSION: u16 = 5;

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VmSlotId(pub usize);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmAssemblyLayout {
    pub functions: HashMap<FunctionId, VmFunctionLayout>,
    pub entrypoints: HashMap<EntrypointId, VmEntrypointLayout>,
    /// Complete semantic binding catalog retained for every executor and
    /// portable-product consumer. The historical field name is serialized and
    /// remains stable; entries are not limited to non-lexical storage.
    pub storage_bindings: HashMap<BindingId, VmStorageBinding>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmFunctionLayout {
    pub function: FunctionId,
    /// Lexical containment, not a display-name or capture-based guess.
    pub parent: Option<FunctionId>,
    pub display_name: String,
    pub source_role: runmat_types::FunctionSourceRole,
    pub private_owner_scope: String,
    pub frame_abi: VmFrameAbi,
    pub binding_slots: HashMap<BindingId, VmSlotId>,
    pub mir_local_slots: HashMap<MirLocalId, VmSlotId>,
    pub captures: Vec<VmCaptureSlot>,
    pub local_count: usize,
    /// Bytecode instruction at which an empty-operand MIR boundary can resume.
    #[serde(default, with = "resume_point_map_serde")]
    pub resume_points: BTreeMap<runmat_types::ProgramPointId, usize>,
}

/// Portable sequence encoding for a map whose structured program-point keys
/// cannot be represented as JSON object keys.
pub(crate) mod resume_point_map_serde {
    use std::collections::BTreeMap;

    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

    use runmat_types::ProgramPointId;

    pub fn serialize<S>(
        points: &BTreeMap<ProgramPointId, usize>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        points.iter().collect::<Vec<_>>().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<BTreeMap<ProgramPointId, usize>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let entries = Vec::<(ProgramPointId, usize)>::deserialize(deserializer)?;
        let mut points = BTreeMap::new();
        for (point, pc) in entries {
            if points.insert(point, pc).is_some() {
                return Err(D::Error::custom("duplicate VM resume program point"));
            }
        }
        Ok(points)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmFrameAbi {
    pub fixed_inputs: Vec<VmSlotId>,
    pub varargin: Option<VmSlotId>,
    pub fixed_outputs: Vec<VmSlotId>,
    pub varargout: Option<VmSlotId>,
    pub implicit_nargin: Option<VmSlotId>,
    pub implicit_nargout: Option<VmSlotId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmCaptureSlot {
    pub binding: BindingId,
    pub from_function: FunctionId,
    pub slot: VmSlotId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmEntrypointLayout {
    pub entrypoint: EntrypointId,
    pub target: FunctionId,
    pub workspace_export: WorkspaceExportPolicy,
    pub exports: Vec<VmWorkspaceExport>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmWorkspaceExport {
    pub binding: BindingId,
    pub name: String,
    pub slot: VmSlotId,
    pub visibility: WorkspaceVisibility,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmStorageBinding {
    pub binding: BindingId,
    pub name: String,
    pub storage: BindingStorage,
}

/// Apply Core's unit-local to session/program function publication map to the
/// retained VM layout. Binding and local-slot identities remain unchanged.
pub fn remap_layout_function_ids(
    layout: &mut VmAssemblyLayout,
    remap: &HashMap<FunctionId, FunctionId>,
) -> Result<(), LayoutError> {
    if remap.is_empty() {
        return Ok(());
    }
    let mut published_ids = HashSet::with_capacity(layout.functions.len());
    for function in layout.functions.keys().copied() {
        let published = remap.get(&function).copied().unwrap_or(function);
        if !published_ids.insert(published) {
            return Err(LayoutError::FunctionRemapCollision(published));
        }
    }
    let mut functions = HashMap::with_capacity(layout.functions.len());
    for (function, mut metadata) in std::mem::take(&mut layout.functions) {
        let published = remap
            .get(&metadata.function)
            .copied()
            .unwrap_or(metadata.function);
        metadata.function = published;
        metadata.parent = metadata
            .parent
            .map(|parent| remap.get(&parent).copied().unwrap_or(parent));
        // Resume points belong to the body's original portable revision;
        // changing its compiler coordinate does not rename program points.
        for capture in &mut metadata.captures {
            capture.from_function = remap
                .get(&capture.from_function)
                .copied()
                .unwrap_or(capture.from_function);
        }
        let published = remap.get(&function).copied().unwrap_or(function);
        functions.insert(published, metadata);
    }
    layout.functions = functions;
    for entrypoint in layout.entrypoints.values_mut() {
        entrypoint.target = remap
            .get(&entrypoint.target)
            .copied()
            .unwrap_or(entrypoint.target);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LayoutError {
    #[error("{0}")]
    OrderedInputLayout(String),
    #[error("layout has no selected function {0:?}")]
    MissingFunction(FunctionId),
    #[error("layout has no MIR body for function {0:?}")]
    MissingMirBody(FunctionId),
    #[error("layout has no binding {0:?}")]
    MissingBinding(BindingId),
    #[error("layout has no slot for binding {binding:?} in function {function:?}")]
    MissingBindingSlot {
        function: FunctionId,
        binding: BindingId,
    },
    #[error("layout function remap collides at {0:?}")]
    FunctionRemapCollision(FunctionId),
}

pub fn derive_layout(
    hir: &HirAssembly,
    mir: &MirAssembly,
) -> Result<VmAssemblyLayout, LayoutError> {
    mir.verify_legacy_function_inputs()
        .map_err(LayoutError::OrderedInputLayout)?;
    if let Some(function) = hir
        .functions
        .iter()
        .find(|function| function.abi.ordered_inputs.is_some())
    {
        return Err(LayoutError::OrderedInputLayout(format!(
            "HIR function {:?} requires ordered executable input support",
            function.id
        )));
    }
    derive_checked_layout(hir, mir)
}

pub(crate) fn derive_layout_selected_ordered_inputs(
    hir: &HirAssembly,
    mir: &MirAssembly,
) -> Result<VmAssemblyLayout, LayoutError> {
    mir.verify_retained_ordered_function_inputs()
        .map_err(LayoutError::OrderedInputLayout)?;
    for body in mir
        .bodies
        .values()
        .filter(|body| body.abi.ordered_inputs.is_some())
    {
        let owner = hir
            .functions
            .iter()
            .find(|function| function.id == body.function)
            .ok_or(LayoutError::MissingFunction(body.function))?;
        if owner.abi != body.abi {
            return Err(LayoutError::OrderedInputLayout(format!(
                "ordered HIR and MIR declarations differ for {:?}",
                body.function,
            )));
        }
    }
    for function in hir
        .functions
        .iter()
        .filter(|function| function.abi.ordered_inputs.is_some())
    {
        if !mir.bodies.contains_key(&function.id) {
            return Err(LayoutError::MissingMirBody(function.id));
        }
        if mir.bodies[&function.id].abi.ordered_inputs.is_none() {
            return Err(LayoutError::OrderedInputLayout(format!(
                "MIR omitted ordered inputs for {:?}",
                function.id,
            )));
        }
    }
    derive_checked_layout(hir, mir)
}

fn derive_checked_layout(
    hir: &HirAssembly,
    mir: &MirAssembly,
) -> Result<VmAssemblyLayout, LayoutError> {
    let mut functions = HashMap::new();
    for function in &hir.functions {
        let body = mir
            .bodies
            .get(&function.id)
            .ok_or(LayoutError::MissingMirBody(function.id))?;
        let metadata = mir
            .functions
            .get(&function.id)
            .ok_or(LayoutError::MissingFunction(function.id))?;
        functions.insert(
            function.id,
            derive_function_layout(hir, function, metadata, body)?,
        );
    }

    let mut entrypoints = HashMap::new();
    for entrypoint in &hir.entrypoints {
        let function_layout = functions
            .get(&entrypoint.target)
            .ok_or(LayoutError::MissingFunction(entrypoint.target))?;
        let exports = match entrypoint.policy.workspace_export {
            WorkspaceExportPolicy::ExportTopLevelBindings | WorkspaceExportPolicy::HostDefined => {
                workspace_exports_for_function(hir, function_layout)?
            }
            WorkspaceExportPolicy::ReturnFunctionOutputs => Vec::new(),
        };
        entrypoints.insert(
            entrypoint.id,
            VmEntrypointLayout {
                entrypoint: entrypoint.id,
                target: entrypoint.target,
                workspace_export: entrypoint.policy.workspace_export.clone(),
                exports,
            },
        );
    }

    let storage_bindings = hir
        .bindings
        .iter()
        .map(|binding| {
            (
                binding.id,
                VmStorageBinding {
                    binding: binding.id,
                    name: binding.name.0.clone(),
                    storage: binding.storage.clone(),
                },
            )
        })
        .collect();

    Ok(VmAssemblyLayout {
        functions,
        entrypoints,
        storage_bindings,
    })
}

fn derive_function_layout(
    hir: &HirAssembly,
    function: &runmat_hir::HirFunction,
    metadata: &runmat_mir::MirFunctionMetadata,
    body: &runmat_mir::MirBody,
) -> Result<VmFunctionLayout, LayoutError> {
    let mut binding_slots = HashMap::new();
    let mut next_slot = 0usize;

    let frame_abi = allocate_frame_abi(&function.abi, &mut binding_slots, &mut next_slot);

    for capture in &metadata.captures {
        allocate_binding_slot(capture.binding, &mut binding_slots, &mut next_slot);
    }
    for binding in &function.locals {
        allocate_binding_slot(*binding, &mut binding_slots, &mut next_slot);
    }
    for local in &body.locals {
        if let Some(binding) = local.binding {
            allocate_binding_slot(binding, &mut binding_slots, &mut next_slot);
        }
    }

    let mut mir_local_slots = HashMap::new();
    for local in &body.locals {
        let slot = if let Some(binding) = local.binding {
            *binding_slots
                .get(&binding)
                .ok_or(LayoutError::MissingBindingSlot {
                    function: function.id,
                    binding,
                })?
        } else {
            let slot = VmSlotId(next_slot);
            next_slot += 1;
            slot
        };
        mir_local_slots.insert(local.id, slot);
    }

    let captures = metadata
        .captures
        .iter()
        .map(|capture| {
            let slot =
                *binding_slots
                    .get(&capture.binding)
                    .ok_or(LayoutError::MissingBindingSlot {
                        function: function.id,
                        binding: capture.binding,
                    })?;
            Ok(VmCaptureSlot {
                binding: capture.binding,
                from_function: capture.from_function,
                slot,
            })
        })
        .collect::<Result<_, LayoutError>>()?;

    for binding in binding_slots.keys() {
        if hir.bindings.get(binding.0).map(|b| b.id) != Some(*binding) {
            return Err(LayoutError::MissingBinding(*binding));
        }
    }

    Ok(VmFunctionLayout {
        function: function.id,
        parent: function.parent,
        display_name: function.name.0.clone(),
        source_role: hir.function_source_role(function),
        private_owner_scope: private_owner_scope_for_function(hir, function),
        frame_abi,
        binding_slots,
        mir_local_slots,
        captures,
        local_count: next_slot,
        resume_points: BTreeMap::new(),
    })
}

fn private_owner_scope_from_name(name: &str) -> Option<String> {
    if let Some((owner, _)) = name.split_once(".__private__.") {
        return Some(owner.to_string());
    }
    name.rsplit_once('.').map(|(owner, _)| owner.to_string())
}

fn private_owner_scope_for_function(
    hir: &HirAssembly,
    function: &runmat_hir::HirFunction,
) -> String {
    if let Some(owner) =
        private_owner_scope_from_name(&function.name.0).filter(|owner| !owner.is_empty())
    {
        return owner;
    }

    let mut parent = function.parent;
    while let Some(parent_id) = parent {
        let Some(parent_function) = hir
            .functions
            .iter()
            .find(|candidate| candidate.id == parent_id)
        else {
            break;
        };
        if let Some(owner) =
            private_owner_scope_from_name(&parent_function.name.0).filter(|owner| !owner.is_empty())
        {
            return owner;
        }
        parent = parent_function.parent;
    }
    String::new()
}

fn allocate_frame_abi(
    abi: &FunctionAbi,
    binding_slots: &mut HashMap<BindingId, VmSlotId>,
    next_slot: &mut usize,
) -> VmFrameAbi {
    VmFrameAbi {
        fixed_inputs: abi
            .fixed_inputs
            .iter()
            .map(|binding| allocate_binding_slot(*binding, binding_slots, next_slot))
            .collect(),
        varargin: abi
            .varargin
            .map(|binding| allocate_binding_slot(binding, binding_slots, next_slot)),
        fixed_outputs: abi
            .fixed_outputs
            .iter()
            .map(|binding| allocate_binding_slot(*binding, binding_slots, next_slot))
            .collect(),
        varargout: abi
            .varargout
            .map(|binding| allocate_binding_slot(binding, binding_slots, next_slot)),
        implicit_nargin: abi
            .implicit_nargin
            .map(|binding| allocate_binding_slot(binding, binding_slots, next_slot)),
        implicit_nargout: abi
            .implicit_nargout
            .map(|binding| allocate_binding_slot(binding, binding_slots, next_slot)),
    }
}

fn allocate_binding_slot(
    binding: BindingId,
    binding_slots: &mut HashMap<BindingId, VmSlotId>,
    next_slot: &mut usize,
) -> VmSlotId {
    if let Some(slot) = binding_slots.get(&binding) {
        return *slot;
    }
    let slot = VmSlotId(*next_slot);
    *next_slot += 1;
    binding_slots.insert(binding, slot);
    slot
}

fn workspace_exports_for_function(
    hir: &HirAssembly,
    function_layout: &VmFunctionLayout,
) -> Result<Vec<VmWorkspaceExport>, LayoutError> {
    let mut exports = Vec::new();
    for (binding, slot) in &function_layout.binding_slots {
        let hir_binding = hir
            .bindings
            .get(binding.0)
            .ok_or(LayoutError::MissingBinding(*binding))?;
        match hir_binding.workspace_visibility {
            WorkspaceVisibility::TopLevel
            | WorkspaceVisibility::ModuleVisible
            | WorkspaceVisibility::ImplicitAns => exports.push(VmWorkspaceExport {
                binding: *binding,
                name: hir_binding.name.0.clone(),
                slot: *slot,
                visibility: hir_binding.workspace_visibility.clone(),
            }),
            WorkspaceVisibility::Hidden => {}
        }
    }
    exports.sort_by_key(|export| export.slot);
    Ok(exports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_hir::{
        BindingName, BindingOwner, BindingRole, CapturedBinding, EntrypointOrigin,
        EntrypointPolicy, FunctionKind, FunctionModifiers, FunctionName, HirBinding, HirBlock,
        HirEntrypoint, HirFunction, ModuleId, Span,
    };
    use runmat_mir::{MirBody, MirFunctionMetadata, MirLocal, MirLocalKind};

    fn mir_metadata(hir: &HirAssembly, id: FunctionId) -> MirFunctionMetadata {
        let function = hir
            .functions
            .iter()
            .find(|function| function.id == id)
            .expect("fixture function");
        MirFunctionMetadata {
            source: runmat_types::ProgramSourceId(0),
            name: function.name.clone(),
            parent: function.parent,
            enclosing_class: function.enclosing_class,
            class_method_owner: None,
            kind: function.kind.clone(),
            source_role: hir.function_source_role(function),
            argument_validations: function.argument_validations.clone(),
            captures: function.captures.clone(),
            modifiers: function.modifiers.clone(),
            span: function.span,
        }
    }

    #[test]
    fn layout_reuses_shared_input_output_binding_slot() {
        let function = FunctionId(0);
        let binding = BindingId(0);
        let assembly = HirAssembly {
            functions: vec![HirFunction {
                id: function,
                module: ModuleId(0),
                parent: None,
                enclosing_class: None,
                name: FunctionName("f".into()),
                kind: FunctionKind::Named,
                params: vec![binding],
                outputs: vec![binding],
                abi: FunctionAbi {
                    fixed_inputs: vec![binding],
                    varargin: None,
                    fixed_outputs: vec![binding],
                    varargout: None,
                    implicit_nargin: None,
                    implicit_nargout: None,
                    ordered_inputs: None,
                },
                argument_validations: Vec::new(),
                locals: Vec::new(),
                captures: Vec::new(),
                modifiers: FunctionModifiers::default(),
                body: HirBlock { statements: vec![] },
                span: Span::default(),
            }],
            bindings: vec![HirBinding {
                id: binding,
                owner: BindingOwner::Function(function),
                name: BindingName("x".into()),
                role: BindingRole::Parameter,
                storage: BindingStorage::Lexical,
                workspace_visibility: WorkspaceVisibility::Hidden,
                declared_span: Span::default(),
            }],
            ..HirAssembly::default()
        };
        let mir = MirAssembly {
            functions: BTreeMap::from([(function, mir_metadata(&assembly, function))]),
            bodies: BTreeMap::from([(
                function,
                MirBody {
                    catch_scopes: Default::default(),
                    function,
                    abi: assembly.functions[0].abi.clone(),
                    locals: vec![MirLocal {
                        id: MirLocalId(0),
                        binding: Some(binding),
                        kind: MirLocalKind::Parameter,
                        span: Span::default(),
                    }],
                    blocks: vec![],
                },
            )]),
            ..MirAssembly::default()
        };

        let layout = derive_layout(&assembly, &mir).expect("layout");
        let function_layout = &layout.functions[&function];
        assert_eq!(function_layout.frame_abi.fixed_inputs, vec![VmSlotId(0)]);
        assert_eq!(function_layout.frame_abi.fixed_outputs, vec![VmSlotId(0)]);
        assert_eq!(function_layout.binding_slots[&binding], VmSlotId(0));
        assert_eq!(function_layout.mir_local_slots[&MirLocalId(0)], VmSlotId(0));
        assert_eq!(function_layout.local_count, 1);
        assert_eq!(layout.storage_bindings[&binding].name, "x");
        assert_eq!(
            layout.storage_bindings[&binding].storage,
            BindingStorage::Lexical
        );
    }

    #[test]
    fn entrypoint_exports_workspace_visible_bindings() {
        let function = FunctionId(0);
        let hidden = BindingId(0);
        let visible = BindingId(1);
        let entrypoint = EntrypointId(0);
        let assembly = HirAssembly {
            functions: vec![HirFunction {
                id: function,
                module: ModuleId(0),
                parent: None,
                enclosing_class: None,
                name: FunctionName("entry".into()),
                kind: FunctionKind::SyntheticEntrypoint,
                params: Vec::new(),
                outputs: Vec::new(),
                abi: FunctionAbi {
                    fixed_inputs: Vec::new(),
                    varargin: None,
                    fixed_outputs: Vec::new(),
                    varargout: None,
                    implicit_nargin: None,
                    implicit_nargout: None,
                    ordered_inputs: None,
                },
                argument_validations: Vec::new(),
                locals: vec![hidden, visible],
                captures: vec![CapturedBinding {
                    binding: hidden,
                    from_function: function,
                }],
                modifiers: FunctionModifiers::default(),
                body: HirBlock { statements: vec![] },
                span: Span::default(),
            }],
            bindings: vec![
                HirBinding {
                    id: hidden,
                    owner: BindingOwner::Function(function),
                    name: BindingName("tmp".into()),
                    role: BindingRole::Local,
                    storage: BindingStorage::Lexical,
                    workspace_visibility: WorkspaceVisibility::Hidden,
                    declared_span: Span::default(),
                },
                HirBinding {
                    id: visible,
                    owner: BindingOwner::Function(function),
                    name: BindingName("x".into()),
                    role: BindingRole::Local,
                    storage: BindingStorage::Lexical,
                    workspace_visibility: WorkspaceVisibility::TopLevel,
                    declared_span: Span::default(),
                },
            ],
            entrypoints: vec![HirEntrypoint {
                id: entrypoint,
                name: None,
                target: function,
                origin: EntrypointOrigin::HostSynthetic,
                policy: EntrypointPolicy {
                    workspace_export: WorkspaceExportPolicy::ExportTopLevelBindings,
                    top_level_await: false,
                },
            }],
            ..HirAssembly::default()
        };
        let mir = MirAssembly {
            functions: BTreeMap::from([(function, mir_metadata(&assembly, function))]),
            bodies: BTreeMap::from([(
                function,
                MirBody {
                    catch_scopes: Default::default(),
                    function,
                    abi: assembly.functions[0].abi.clone(),
                    locals: vec![
                        MirLocal {
                            id: MirLocalId(0),
                            binding: Some(hidden),
                            kind: MirLocalKind::Binding,
                            span: Span::default(),
                        },
                        MirLocal {
                            id: MirLocalId(1),
                            binding: Some(visible),
                            kind: MirLocalKind::Binding,
                            span: Span::default(),
                        },
                    ],
                    blocks: vec![],
                },
            )]),
            ..MirAssembly::default()
        };

        let layout = derive_layout(&assembly, &mir).expect("layout");
        let exports = &layout.entrypoints[&entrypoint].exports;
        assert_eq!(exports.len(), 1);
        assert_eq!(exports[0].binding, visible);
        assert_eq!(exports[0].name, "x");
    }

    #[test]
    fn function_id_remap_rejects_layout_collisions_without_mutating_layout() {
        let function_layout = |function| VmFunctionLayout {
            function,
            parent: None,
            display_name: format!("function_{}", function.0),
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
            mir_local_slots: HashMap::new(),
            captures: Vec::new(),
            local_count: 0,
            resume_points: BTreeMap::new(),
        };
        let first = FunctionId(0);
        let second = FunctionId(1);
        let mut layout = VmAssemblyLayout {
            functions: HashMap::from([
                (first, function_layout(first)),
                (second, function_layout(second)),
            ]),
            entrypoints: HashMap::new(),
            storage_bindings: HashMap::new(),
        };
        let original = layout.clone();

        let error = remap_layout_function_ids(&mut layout, &HashMap::from([(second, first)]))
            .expect_err("two functions cannot publish to one layout identity");

        assert_eq!(error, LayoutError::FunctionRemapCollision(first));
        assert_eq!(layout, original);
    }
}
