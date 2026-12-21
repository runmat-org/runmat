//! Session-scoped class registrations, executable method bindings, and static values.
//!
//! Immutable class/member declarations belong to `runmat-types`. These records
//! are the live runtime projection: they may contain executable names and live
//! default/static values and therefore intentionally remain outside the static
//! declaration schema.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Once;

use runmat_gc_api::{GcHandle, Trace, Tracer};
use runmat_types::{
    standard, CallableFallbackPolicy, CallableIdentity, ClassIdentity, EventAccess,
    EventDeclaration, MemberAccess, MemberName, MethodName, QualifiedName, StaticClassIdentity,
    SymbolName,
};
use runmat_value::Value;

pub mod default_literal;
mod event_data;
mod lineage;
pub(crate) mod model_class;
mod object_literal;
mod registration;
mod retained;
mod revision;
mod selected;
pub use object_literal::construct_class_literal_in_context;
pub mod declaration;
pub use event_data::{
    default_event_data, is_event_data_value, prepare_event_data, EventDataError, PreparedEventData,
};
pub use registration::{
    prepare_selected_class_projection, register_checked_class, register_checked_classes,
    register_open_class_declarations, CheckedClassRegistration,
};
pub use retained::visit_static_property_retained_values;
pub use revision::ClassRegistryRevision;
pub(crate) use selected::display_metadata_unavailable;
pub(crate) use selected::{
    checked_receiver_facts, checked_receiver_projection, compatible_payload,
};
pub use selected::{
    SelectedClassProjection, SelectedReceiverMethodDeclaration, SelectedReceiverView,
};
mod standard_methods;
pub(crate) use standard_methods::{
    ensure_datetime_registered, ensure_matlab_release_registered,
    standard_release_object_revisions, standard_runtime_methods,
    validate_bootstrapped_value_receiver, with_bootstrapped_value_property,
};

#[derive(Debug, Clone)]
pub struct RuntimeProperty {
    /// Exact source order and optional visibility. None means no such evidence.
    pub display: Option<runmat_types::PropertyDisplayFacts>,
    pub name: MemberName,
    pub is_static: bool,
    pub is_constant: bool,
    pub is_dependent: bool,
    pub get_access: MemberAccess,
    pub set_access: MemberAccess,
    pub default_value: Option<Value>,
}

/// Instance receiver queries never import a later class's default Value.
/// This projection is also used for ordinary instances so both branches of
/// one property read share the same non-owning metadata shape.
pub(crate) fn receiver_property_declaration(
    property: RuntimeProperty,
) -> runmat_value::SelectedReceiverPropertyDeclaration {
    runmat_value::SelectedReceiverPropertyDeclaration {
        transient_default: None,
        display: property.display,
        is_static: property.is_static,
        is_constant: property.is_constant,
        is_dependent: property.is_dependent,
        get_access: property.get_access.clone(),
        set_access: property.set_access.clone(),
        constant: None,
    }
}

/// Resolve an ordinary value's declared property.
pub(crate) fn lookup_value_receiver_property(
    object: &runmat_value::ObjectInstance,
    name: &MemberName,
) -> Option<(
    runmat_value::SelectedReceiverPropertyDeclaration,
    ClassIdentity,
)> {
    lookup_property(object.class_name(), name)
        .map(|(property, owner)| (receiver_property_declaration(property), owner))
}

#[derive(Debug, Clone)]
pub struct RuntimeMethod {
    pub display: Option<runmat_types::DisplayAttributeFacts>,
    pub name: MethodName,
    pub role: runmat_types::ClassMethodRole,
    pub is_static: bool,
    pub is_abstract: bool,
    pub is_sealed: bool,
    pub access: MemberAccess,
    /// Declaration-time spelling resolved into `BoundRuntimeMethod::callable`
    /// during class registration. Execution never reinterprets this string.
    pub function_name: String,
    pub implicit_class_argument: Option<ClassIdentity>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeMethodCallingConvention {
    Direct,
    StandardSubstruct,
}

#[derive(Debug, Clone)]
pub struct BoundRuntimeMethod {
    pub registry_generation: ClassRegistryRevision,
    pub declaration: RuntimeMethod,
    pub declaring_class: ClassIdentity,
    pub callable: CallableIdentity,
    /// Exact issued function authority, when the class was admitted from a
    /// retained executable rather than a textual declaration.
    pub bound_function: Option<runmat_value::BoundFunctionBinding>,
    pub fallback: CallableFallbackPolicy,
    pub convention: RuntimeMethodCallingConvention,
}

#[derive(Debug, Clone)]
pub struct RuntimeClass<P = Option<ClassIdentity>> {
    pub display: Option<runmat_types::DisplayAttributeFacts>,
    pub name: ClassIdentity,
    /// The legacy one-parent producer uses Option. Registry state and
    /// checked multi-parent producers use DirectSuperclasses.
    pub parent: P,
    pub properties: HashMap<MemberName, RuntimeProperty>,
    pub methods: HashMap<MethodName, RuntimeMethod>,
    pub events: HashMap<MemberName, EventDeclaration>,
}

/// Canonical inheritance metadata after registration. None means the
/// attribute was omitted; explicit false forbids handle ancestry.
#[derive(Debug, Clone, Default)]
pub struct DirectSuperclasses {
    /// Explicit operator precedence only. These classes never enter the inheritance graph.
    pub inferior_classes: Vec<ClassIdentity>,
    pub names: Vec<ClassIdentity>,
    pub handle_compatible: Option<bool>,
}

impl From<Option<ClassIdentity>> for DirectSuperclasses {
    fn from(parent: Option<ClassIdentity>) -> Self {
        Self {
            names: parent.into_iter().collect(),
            handle_compatible: None,
            inferior_classes: Vec::new(),
        }
    }
}

pub type RegisteredRuntimeClass = RuntimeClass<DirectSuperclasses>;

impl<P: Into<DirectSuperclasses>> RuntimeClass<P> {
    fn into_registered(self) -> RegisteredRuntimeClass {
        RuntimeClass {
            display: self.display,
            name: self.name,
            parent: self.parent.into(),
            properties: self.properties,
            methods: self.methods,
            events: self.events,
        }
    }
}

/// Session-aware registration check for lazily installed builtin classes.
///
/// Unlike a thread-local boolean, this consults the active runtime context's
/// class registry, so two interleaved sessions on one native or WASM thread
/// cannot cause one another to skip registration.
pub struct ClassRegistration {
    class_name: StaticClassIdentity,
}

impl ClassRegistration {
    pub const fn new(class_name: StaticClassIdentity) -> Self {
        Self { class_name }
    }

    fn get(&self) -> bool {
        with_state(|state| state.registrations.contains(&self.class_name))
    }

    /// Read fence for an already installed canonical builtin registration.
    /// This issues no class or callable authority and allocates no identity.
    pub(crate) fn current_builtin_revision_in_context(
        &self,
        runtime: &crate::context::RuntimeContext,
    ) -> Option<u64> {
        let name = self.class_name.display_name();
        if runtime
            .selected_class_projection()
            .is_some_and(|selected| selected.classes.contains_key(name))
        {
            return None;
        }
        let state = runtime.state().classes.borrow();
        if !state.registrations.contains(&self.class_name) || !state.classes.contains_key(name) {
            return None;
        }
        state.builtin_issuances.get(name).copied()
    }

    /// Install the canonical method bindings for native objects whose
    /// properties live directly on the instance. Never replace a loaded class.
    pub(crate) fn ensure_declared_object(&self) -> crate::BuiltinResult<()> {
        let name = self.class_name.owned();
        if !self.get() && get_class(&name).is_none() {
            self.ensure(|| {
                let declaration = runmat_builtins::standard_class_declaration(&name)
                    .expect("native receiver requires a class declaration");
                let display = Some(declaration.display_declaration().attributes());
                let parent = declaration
                    .parent
                    .as_ref()
                    .map(|p| ClassIdentity::from(p.display_name().expect("qualified base class")));
                let properties = declaration
                    .properties
                    .into_iter()
                    .enumerate()
                    .map(|(declaration_index, p)| {
                        let attrs = p.attributes;
                        (
                            p.name.clone(),
                            RuntimeProperty {
                                display: Some(runmat_types::PropertyDisplayFacts {
                                    events: Default::default(),
                                    is_transient: false,
                                    declaration_index,
                                    is_hidden: Some(attrs.is_hidden),
                                    is_abstract: None,
                                }),
                                name: p.name,
                                is_static: attrs.is_static,
                                is_constant: attrs.is_constant,
                                is_dependent: attrs.is_dependent,
                                get_access: attrs.get_access,
                                set_access: attrs.set_access,
                                default_value: None,
                            },
                        )
                    })
                    .collect();
                register_class_with_ownership(
                    RuntimeClass {
                        name: name.clone(),
                        display,
                        parent,
                        properties,
                        methods: standard_runtime_methods(self.class_name),
                        events: Default::default(),
                    },
                    declaration.is_sealed,
                    declaration.is_abstract,
                    true,
                );
            });
        }
        if !is_registered_builtin_class(&name) {
            return Err(crate::build_runtime_error(format!(
                "{} is already defined by another class",
                name.display_name()
            ))
            .with_identifier("RunMat:class:ConflictingDefinition")
            .build());
        }
        Ok(())
    }

    pub fn ensure(&self, register: impl FnOnce()) {
        if self.get() {
            return;
        }
        register();
        with_state_mut(|state| {
            state.registrations.insert(self.class_name);
        });
    }
}

thread_local! {
    static FALLBACK_STATE: RefCell<RuntimeClassState> = RefCell::new(RuntimeClassState::for_session());
    static CONTEXT_STATES: RefCell<Vec<std::rc::Weak<crate::context::RuntimeContextState>>> =
        const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Clone)]
pub(crate) struct RuntimeClassState {
    generation: u64,
    classes: HashMap<ClassIdentity, RegisteredRuntimeClass>,
    method_bindings: HashMap<(ClassIdentity, MethodName), BoundRuntimeMethod>,
    sealed: HashSet<ClassIdentity>,
    abstract_classes: HashSet<ClassIdentity>,
    static_values: HashMap<(ClassIdentity, String), Value>,
    enum_instances: HashMap<(ClassIdentity, String), (ClassRegistryRevision, Value)>,
    enumerations: HashMap<ClassIdentity, Vec<runmat_types::EnumerationDeclaration>>,
    registrations: HashSet<StaticClassIdentity>,
    builtin_issuances: HashMap<ClassIdentity, u64>,
}

impl Default for RuntimeClassState {
    fn default() -> Self {
        let classes = primitive_class_registry();
        let method_bindings = bind_class_methods(&classes, ClassRegistryRevision::Current(1));
        let builtin_issuances = classes
            .keys()
            .map(ToOwned::to_owned)
            .map(|class| (class, 1))
            .collect();
        Self {
            generation: 1,
            classes,
            method_bindings,
            sealed: HashSet::new(),
            abstract_classes: standard::CLASS_MIXINS
                .into_iter()
                .map(StaticClassIdentity::owned)
                .collect(),
            static_values: HashMap::new(),
            enum_instances: HashMap::new(),
            enumerations: HashMap::new(),
            registrations: HashSet::new(),
            builtin_issuances,
        }
    }
}

impl RuntimeClassState {
    pub(crate) fn for_session() -> Self {
        let mut state = Self::default();
        // Fixed value metadata belongs to session startup. Keep the separate
        // primitive baseline for checked products and authored class ancestry.
        let definitions = standard_methods::bootstrapped_value_definitions().into_iter();
        #[cfg(not(target_arch = "wasm32"))]
        let definitions = definitions.chain([crate::context::builtin_build_plan_definition()]);
        for definition in definitions {
            let definition = definition.into_registered();
            state
                .method_bindings
                .extend(bind_methods_for_class_with_ownership(
                    &definition,
                    ClassRegistryRevision::Current(state.generation),
                    None,
                    true,
                ));
            state
                .builtin_issuances
                .insert(definition.name.clone(), state.generation);
            state.classes.insert(definition.name.clone(), definition);
        }
        state
            .registrations
            .extend(standard_methods::BOOTSTRAPPED_VALUE_CLASSES);
        state
    }
}

pub(crate) fn register_context_state(state: &std::rc::Rc<crate::context::RuntimeContextState>) {
    CONTEXT_STATES.with(|states| {
        let mut states = states.borrow_mut();
        states.retain(|state| state.strong_count() > 0);
        if !states
            .iter()
            .filter_map(std::rc::Weak::upgrade)
            .any(|existing| std::rc::Rc::ptr_eq(&existing, state))
        {
            states.push(std::rc::Rc::downgrade(state));
        }
    });
}

fn ensure_gc_root_provider() {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        runmat_gc::register_external_root_provider(
            "runmat-runtime-class-statics",
            static_property_gc_roots,
        );
    });
}

/// This thread's static property values are GC roots the collector reads at
/// the thread's safepoints.
fn mark_static_values_thread_active() {
    runmat_gc::gc_note_external_roots_on_current_thread();
}

/// This thread's static property roots, or `None` while its class state is
/// mutably borrowed.
pub fn static_property_gc_roots() -> Option<Vec<GcHandle>> {
    struct RootCollector(Vec<GcHandle>);
    impl Tracer for RootCollector {
        fn mark(&mut self, handle: GcHandle) {
            self.0.push(handle);
        }
    }
    let mut collector = RootCollector(Vec::new());
    retained::visit_values(&mut |value| value.trace(&mut collector))?;
    Some(collector.0)
}

fn primitive_class_registry() -> HashMap<ClassIdentity, RegisteredRuntimeClass> {
    let mut registry = HashMap::new();
    for class_name in standard::NUMERIC_AND_LOGICAL_CLASSES {
        registry.insert(
            class_name.owned(),
            RuntimeClass {
                display: None,
                events: Default::default(),
                name: class_name.owned(),
                parent: DirectSuperclasses::default(),
                properties: HashMap::new(),
                methods: standard_runtime_methods(class_name),
            },
        );
    }
    for (name, parent) in [
        (standard::HANDLE, None),
        (standard::DYNAMIC_PROPERTIES, Some(standard::HANDLE)),
        (standard::EVENT_DATA, Some(standard::HANDLE)),
        (standard::METADATA_PROPERTY, None),
        (standard::METADATA_DYNAMIC_PROPERTY, Some(standard::HANDLE)),
    ] {
        registry.insert(
            name.owned(),
            RuntimeClass {
                display: None,
                events: Default::default(),
                name: name.owned(),
                parent: parent.map(StaticClassIdentity::owned).into(),
                properties: HashMap::new(),
                methods: HashMap::new(),
            },
        );
    }
    for mixin in standard::CLASS_MIXINS {
        let name = mixin.owned();
        let declaration =
            runmat_builtins::standard_class_declaration(&name).expect("standard mixin");
        let methods = declaration
            .methods
            .into_iter()
            .map(|method| {
                let key = method.name;
                (
                    key.clone(),
                    RuntimeMethod {
                        display: None,
                        function_name: key.0.as_str().to_owned(),
                        name: key,
                        is_static: false,
                        is_abstract: false,
                        is_sealed: method.attributes.is_sealed,
                        access: method.attributes.access,
                        implicit_class_argument: None,
                        role: runmat_types::ClassMethodRole::Ordinary,
                    },
                )
            })
            .collect();
        let parent = DirectSuperclasses {
            names: if standard::mixin_is_handle(&name) {
                vec![standard::HANDLE.owned()]
            } else {
                vec![]
            },
            handle_compatible: Some(true),
            inferior_classes: vec![],
        };
        registry.insert(
            name.clone(),
            RuntimeClass {
                display: None,
                events: Default::default(),
                name,
                parent,
                properties: HashMap::new(),
                methods,
            },
        );
    }
    for (name, parent, methods) in [
        (
            standard::IO_DATASTORE,
            DirectSuperclasses::from(Some(standard::HANDLE.owned())),
            &["readall", "preview"][..],
        ),
        (
            standard::IO_DATASTORE_SUBSETTABLE,
            DirectSuperclasses {
                names: Vec::new(),
                handle_compatible: Some(true),
                inferior_classes: Vec::new(),
            },
            &["subset", "partition", "numpartitions", "shuffle"][..],
        ),
    ] {
        registry.insert(
            name.owned(),
            RuntimeClass {
                display: None,
                events: Default::default(),
                name: name.owned(),
                parent,
                properties: HashMap::new(),
                methods: custom_datastore_base_methods(methods),
            },
        );
    }
    // nnet.layer.Layer, the base class of custom deep learning layers, and
    // nnet.layer.Formattable, the mixin of layers that take formatted
    // dlarray inputs. The subclass defines predict (and optionally forward).
    runmat_value::BuiltinObjectArrayFamily::set_custom_layer_class_test(|class| {
        is_class_or_subclass(class, &standard::NNET_LAYER.owned())
    });
    registry.insert(
        standard::NNET_LAYER.owned(),
        RuntimeClass {
            display: None,
            events: Default::default(),
            name: standard::NNET_LAYER.owned(),
            parent: DirectSuperclasses::default(),
            properties: nnet_layer_properties(),
            methods: HashMap::new(),
        },
    );
    registry.insert(
        standard::NNET_FORMATTABLE.owned(),
        RuntimeClass {
            display: None,
            events: Default::default(),
            name: standard::NNET_FORMATTABLE.owned(),
            parent: DirectSuperclasses::default(),
            properties: HashMap::new(),
            methods: HashMap::new(),
        },
    );
    for class_name in [standard::GPU_ARRAY, standard::PATTERN] {
        registry.insert(
            class_name.owned(),
            RuntimeClass {
                display: None,
                events: Default::default(),
                name: class_name.owned(),
                parent: DirectSuperclasses::default(),
                properties: HashMap::new(),
                methods: standard_runtime_methods(class_name),
            },
        );
    }
    let dynamic_property_class = ClassIdentity::from("matlab.metadata.DynamicProperty");
    if let Some(class) = registry.get_mut(&standard::EVENT_DATA.owned()) {
        for name in ["Source", "EventName"] {
            let member = MemberName::from(name);
            class.properties.insert(
                member.clone(),
                RuntimeProperty {
                    display: None,
                    name: member,
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Public,
                    set_access: MemberAccess::Private,
                    default_value: None,
                },
            );
        }
    }
    if let Some(class) = registry.get_mut(&dynamic_property_class) {
        class.methods.insert(
            "delete".into(),
            RuntimeMethod {
                display: None,
                name: "delete".into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: "matlab.metadata.DynamicProperty.delete".into(),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        );
    }
    registry
}

/// Immutable built-in parent identities whose constructor is intrinsically
/// implicit. This is a property of the standard registry, not its mutable
/// session contents or a same-named user source file.
pub fn has_intrinsic_implicit_constructor(name: &ClassIdentity) -> bool {
    if standard::CLASS_MIXINS
        .into_iter()
        .chain(standard::NUMERIC_AND_LOGICAL_CLASSES)
        .any(|class| name.is(class))
    {
        return true;
    }
    [
        standard::HANDLE,
        standard::DYNAMIC_PROPERTIES,
        standard::EVENT_DATA,
        standard::METADATA_PROPERTY,
        standard::METADATA_DYNAMIC_PROPERTY,
        standard::UNIT_TEST_CASE,
        standard::MOCK_TEST_CASE,
        standard::PERF_TEST_CASE,
        standard::UNIT_TEST_RUNNER_PLUGIN,
        standard::UNIT_TEST_PARALLELIZABLE,
        standard::IO_DATASTORE,
        standard::IO_DATASTORE_SUBSETTABLE,
        standard::NNET_LAYER,
        standard::NNET_FORMATTABLE,
    ]
    .into_iter()
    .any(|class| name.is(class))
}

/// The `nnet.layer.Layer` properties and their defaults: an unnamed layer
/// with one input `in` and one output `out`.
fn nnet_layer_properties() -> HashMap<MemberName, RuntimeProperty> {
    let text = |value: &str| Value::CharArray(runmat_value::CharArray::new_row(value));
    let names = |value: &str| {
        Value::Cell(runmat_value::CellArray::new(vec![text(value)], 1, 1).expect("one port name"))
    };
    runmat_builtins::NNET_LAYER_PROPERTIES
        .into_iter()
        .map(|name| {
            let default = match name {
                "NumInputs" | "NumOutputs" => Value::Num(1.0),
                "InputNames" => names("in"),
                "OutputNames" => names("out"),
                _ => text(""),
            };
            let member = MemberName::from(name);
            (
                member.clone(),
                RuntimeProperty {
                    display: None,
                    name: member,
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Public,
                    set_access: MemberAccess::Public,
                    default_value: Some(default),
                },
            )
        })
        .collect()
}

/// The concrete methods a custom datastore inherits from `matlab.io.Datastore`
/// and `matlab.io.datastore.Subsettable`. They are the datastore methods,
/// which call the subclass's own `read`, `hasdata`, `reset`,
/// `numobservations` and `subsetByReadIndices`.
fn custom_datastore_base_methods(names: &[&str]) -> HashMap<MethodName, RuntimeMethod> {
    names
        .iter()
        .map(|&name| {
            let method = MethodName::from(name);
            (
                method.clone(),
                RuntimeMethod {
                    display: None,
                    name: method,
                    is_static: false,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Public,
                    function_name: format!("datastore.{name}"),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            )
        })
        .collect()
}

pub fn register_class(def: RuntimeClass<impl Into<DirectSuperclasses>>) {
    register_class_with_ownership(def, false, false, false);
}

/// Publish a runtime-owned class from a compile-time class identity. An
/// ordinary/source re-registration of the same class invalidates this marker.
/// Declared builtin method targets bind directly, without same-name user-function
/// capture. Non-builtin declarations retain the ordinary resolution fallback.
pub fn register_builtin_class(
    identity: StaticClassIdentity,
    def: RuntimeClass<impl Into<DirectSuperclasses>>,
) {
    register_builtin_class_kind(identity, def, false);
}

pub(crate) fn register_abstract_builtin_class(identity: StaticClassIdentity, def: RuntimeClass) {
    register_builtin_class_kind(identity, def, true);
}

fn register_builtin_class_kind(
    identity: StaticClassIdentity,
    def: RuntimeClass<impl Into<DirectSuperclasses>>,
    is_abstract: bool,
) {
    assert!(
        def.name.is(identity),
        "builtin class registration identity mismatch"
    );
    register_class_with_ownership(def, false, is_abstract, true);
}

pub fn register_class_with_sealed(def: RuntimeClass, is_sealed: bool) {
    register_class_with_modifiers(def, is_sealed, false);
}

pub fn register_class_with_modifiers(def: RuntimeClass, is_sealed: bool, is_abstract: bool) {
    register_class_with_ownership(def, is_sealed, is_abstract, false);
}

fn register_class_with_ownership(
    def: RuntimeClass<impl Into<DirectSuperclasses>>,
    is_sealed: bool,
    is_abstract: bool,
    runtime_owned: bool,
) {
    let def = def.into_registered();
    assert!(
        def.parent.names.len() <= 1 && def.parent.handle_compatible.is_none(),
        "new inheritance metadata requires checked class registration"
    );
    retained::note_default_roots(&def);
    let class_name = def.name.clone();
    with_state_mut(|state| {
        registration::validate_legacy_replacement(state, &def, is_sealed, is_abstract)
            .expect("legacy registration would invalidate checked inheritance");
        state.builtin_issuances.remove(&class_name);
        state.generation = state.generation.wrapping_add(1).max(1);
        let bindings = bind_methods_for_class_with_ownership(
            &def,
            ClassRegistryRevision::Current(state.generation),
            None,
            runtime_owned,
        )
        .collect::<Vec<_>>();
        state
            .method_bindings
            .retain(|(owner, _), _| owner != &class_name);
        state.method_bindings.extend(bindings);
        state.classes.insert(class_name.clone(), def);
        if runtime_owned {
            state
                .builtin_issuances
                .insert(class_name.clone(), state.generation);
        }
        set_membership(&mut state.sealed, &class_name, is_sealed);
        set_membership(&mut state.abstract_classes, &class_name, is_abstract);
        state.enumerations.entry(class_name).or_default();
    });
}

pub fn class_registry_generation() -> ClassRegistryRevision {
    selected_projection()
        .map(|selected| selected.generation)
        .unwrap_or_else(|| with_state(|state| ClassRegistryRevision::Current(state.generation)))
}

/// Resolve a legacy execution-frame spelling to its registered typed method.
/// This is the only boundary where declaration text is interpreted as caller
/// identity; protocol execution uses the returned identities exclusively.
pub fn caller_method_for_function(function_name: &str) -> Option<(ClassIdentity, MethodName)> {
    let selected = selected_projection();
    if let Some(selected) = selected.as_deref() {
        let mut matches = selected
            .method_bindings
            .iter()
            .filter(|(_, bound)| bound.declaration.function_name == function_name)
            .map(|((class, method), _)| (class.clone(), method.clone()));
        if let Some(unique) = matches.next() {
            return matches.next().is_none().then_some(unique);
        }
    }
    with_state(|state| {
        let mut matches = state
            .method_bindings
            .iter()
            .filter(|((class, _), _)| {
                selected
                    .as_deref()
                    .is_none_or(|projection| !projection.classes.contains_key(class))
            })
            .filter(|(_, bound)| bound.declaration.function_name == function_name)
            .map(|((class, method), _)| (class.clone(), method.clone()));
        let unique = matches.next()?;
        matches.next().is_none().then_some(unique)
    })
}

fn set_membership(registry: &mut HashSet<ClassIdentity>, name: &ClassIdentity, present: bool) {
    if present {
        registry.insert(name.clone());
    } else {
        registry.remove(name);
    }
}

pub(crate) fn register_enumeration<const N: usize>(
    class: runmat_types::StaticClassIdentity,
    members: [&str; N],
) {
    crate::class_registry::register_builtin_class(
        class,
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: class.into(),
            parent: None,
            properties: Default::default(),
            methods: Default::default(),
        },
    );
    crate::class_registry::register_class_enumerations(&class.owned(), members.map(str::to_owned));
}

pub fn register_class_enumerations(
    class_name: &ClassIdentity,
    members: impl IntoIterator<Item = String>,
) {
    with_state_mut(|state| {
        let entry = state.enumerations.entry(class_name.clone()).or_default();
        entry.clear();
        entry.extend(
            members
                .into_iter()
                .map(|name| runmat_types::EnumerationDeclaration {
                    name: MemberName(name),
                    numeric_initializer: None,
                    declared_attributes: Vec::new(),
                    span: Default::default(),
                }),
        );
    });
}

fn with_enumerations<T>(
    class: &ClassIdentity,
    query: impl FnOnce(&[runmat_types::EnumerationDeclaration]) -> T,
) -> T {
    if let Some(selected) = selected_projection() {
        if selected.classes.contains_key(class) {
            return query(
                selected
                    .enumerations
                    .get(class)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
            );
        }
    }
    with_state(|state| {
        query(
            state
                .enumerations
                .get(class)
                .map(Vec::as_slice)
                .unwrap_or_default(),
        )
    })
}

pub fn class_has_enumeration_member(class: &ClassIdentity, member: &str) -> bool {
    with_enumerations(class, |members| members.iter().any(|m| m.name.0 == member))
}

pub(crate) fn enumeration_number(class: &ClassIdentity, member: &str) -> Option<f64> {
    with_enumerations(class, |members| {
        members
            .iter()
            .find(|m| m.name.0 == member)?
            .numeric_initializer
            .map(f64::from_bits)
    })
}

pub(crate) fn class_is_enumeration(class: &ClassIdentity) -> bool {
    with_enumerations(class, |members| !members.is_empty())
}

pub(crate) fn class_enumeration_members(class: &ClassIdentity) -> Option<Vec<String>> {
    with_enumerations(class, |members| {
        (!members.is_empty()).then(|| members.iter().map(|m| m.name.0.clone()).collect())
    })
}

pub fn get_class(name: &ClassIdentity) -> Option<RegisteredRuntimeClass> {
    let selected = selected_projection();
    with_state(|state| effective_class(state, selected.as_deref(), name).cloned())
}

pub(crate) fn construction_classes(
    name: &ClassIdentity,
) -> Result<Option<(Vec<RegisteredRuntimeClass>, bool)>, crate::RuntimeError> {
    let selected = selected_projection();
    with_state(|state| {
        let lookup = |class: &ClassIdentity| effective_class(state, selected.as_deref(), class);
        if lookup(name).is_none() {
            return Ok(None);
        }
        let branch = object_literal::construction_lineage(name, lookup)?;
        // Companion registration may include classes the script never constructs.
        // Resolve inherited obligations at the constructor call so try/catch
        // observes the error there, including for separately admitted parents.
        for class in &branch.initialization {
            for (method, declaration) in &class.methods {
                if !declaration.is_abstract {
                    continue;
                }
                let effective = lineage::method(name, method, lookup, true).map_err(|()| {
                    crate::runtime_error::semantic_error(
                        "ClassMemberAmbiguous",
                        format!("Class '{name}' has conflicting implementations of '{method}'."),
                    )
                })?;
                if effective.is_none_or(|(_, implementation)| implementation.is_abstract) {
                    return Err(crate::runtime_error::semantic_error(
                        "AbstractMethodMissing",
                        format!("Class '{name}' must implement abstract method '{method}'."),
                    ));
                }
            }
        }
        let is_handle = branch
            .ordered
            .iter()
            .any(|class| class.is(standard::HANDLE));
        let defaults = branch
            .initialization
            .into_iter()
            .filter(|class| !class.name.is(standard::HANDLE))
            .cloned()
            .collect();
        Ok(Some((defaults, is_handle)))
    })
}

/// The registered constructor name admitted by both descriptor deferral and
/// fallback dispatch. Filesystem class folders are not registry authority.
pub fn registered_constructor_identity(name: &str) -> Option<ClassIdentity> {
    let identity = ClassIdentity::new(name).ok()?;
    if crate::context::is_installed_build_task_snapshot_class(&identity) {
        return None;
    }
    let selected = selected_projection();
    with_state(|state| effective_class(state, selected.as_deref(), &identity).is_some())
        .then_some(identity)
}

/// A class installed through a compile-time builtin registration, rather
/// than a source declaration discovered by a name-keyed registry lookup.
#[derive(Clone, Debug)]
pub struct BuiltinClassIssuance {
    class: ClassIdentity,
    revision: u64,
    session: Option<crate::context::RuntimeContextLocalId>,
}

impl BuiltinClassIssuance {
    pub fn class(&self) -> &ClassIdentity {
        &self.class
    }

    pub fn is_current_in_context(&self, runtime: &crate::context::RuntimeContext) -> bool {
        if self.session != Some(runtime.local_identity())
            || runtime
                .selected_class_projection()
                .is_some_and(|selected| selected.classes.contains_key(&self.class))
        {
            return false;
        }
        let state = runtime.state().classes.borrow();
        state.classes.contains_key(&self.class)
            && state.builtin_issuances.get(&self.class) == Some(&self.revision)
    }

    pub fn is_current_ordinary(&self) -> bool {
        if let Some(runtime) = crate::context::legacy::active() {
            return self.is_current_in_context(&runtime);
        }
        if self.session.is_none() {
            return FALLBACK_STATE.with(|state| {
                let state = state.borrow();
                state.classes.contains_key(&self.class)
                    && state.builtin_issuances.get(&self.class) == Some(&self.revision)
            });
        }
        false
    }
}

pub fn issue_builtin_class_in_context(
    runtime: &crate::context::RuntimeContext,
    class: &ClassIdentity,
) -> Option<BuiltinClassIssuance> {
    if runtime
        .selected_class_projection()
        .is_some_and(|selected| selected.classes.contains_key(class))
    {
        return None;
    }
    let state = runtime.state().classes.borrow();
    let revision = *state.builtin_issuances.get(class)?;
    state
        .classes
        .contains_key(class)
        .then(|| BuiltinClassIssuance {
            class: class.clone(),
            revision,
            session: Some(runtime.local_identity()),
        })
}

pub fn issue_builtin_class_ordinary(class: &ClassIdentity) -> Option<BuiltinClassIssuance> {
    if let Some(runtime) = crate::context::legacy::active() {
        return issue_builtin_class_in_context(&runtime, class);
    }
    FALLBACK_STATE.with(|state| {
        let state = state.borrow();
        let revision = *state.builtin_issuances.get(class)?;
        state
            .classes
            .contains_key(class)
            .then(|| BuiltinClassIssuance {
                class: class.clone(),
                revision,
                session: None,
            })
    })
}

pub fn is_registered_builtin_class(class: &ClassIdentity) -> bool {
    crate::context::legacy::active().map_or_else(
        || issue_builtin_class_ordinary(class).is_some(),
        |runtime| issue_builtin_class_in_context(&runtime, class).is_some(),
    )
}

#[derive(Debug, Clone)]
pub struct RegisteredStaticMethodName {
    pub class: ClassIdentity,
    pub method_name: MethodName,
    pub declaration: RuntimeMethod,
    pub declaring_class: ClassIdentity,
}

/// Shared read-only admission for a public static method spelling.
pub fn registered_public_static_method(name: &str) -> Option<RegisteredStaticMethodName> {
    let (class_name, method_name) = name.rsplit_once('.')?;
    if class_name.trim().is_empty() || method_name.trim().is_empty() {
        return None;
    }
    let class = registered_constructor_identity(class_name)?;
    let method = MethodName::from(method_name);
    registered_public_static_member(class, method)
}

/// Typed continuation after the external/source name boundary has parsed its
/// class and member. Class inheritance and visibility remain registry-owned.
pub(crate) fn registered_public_static_member(
    class: ClassIdentity,
    method: MethodName,
) -> Option<RegisteredStaticMethodName> {
    let (declaration, declaring_class) = lookup_method(&class, &method)?;
    (declaration.is_static && declaration.access == MemberAccess::Public).then_some(
        RegisteredStaticMethodName {
            class,
            method_name: method,
            declaration,
            declaring_class,
        },
    )
}

pub fn class_names() -> Vec<ClassIdentity> {
    let mut names = with_state(|state| {
        state
            .classes
            .keys()
            .map(ToOwned::to_owned)
            .collect::<Vec<_>>()
    });
    if let Some(selected) = selected_projection() {
        let extra = selected
            .classes
            .keys()
            .filter(|name| !names.contains(name))
            .cloned()
            .collect::<Vec<_>>();
        names.extend(extra);
    }
    names
}

/// Resolve the declaring class context for a runtime function name. Executors
/// use this shared lookup to apply identical private/protected member access.
pub fn class_context_for_function(function_name: &str) -> Option<ClassIdentity> {
    caller_method_for_function(function_name).map(|(class, _)| class)
}

pub fn is_class_sealed(name: &ClassIdentity) -> bool {
    if let Some(selected) = selected_projection() {
        if selected.classes.contains_key(name) {
            return selected.sealed.contains(name);
        }
    }
    with_state(|state| state.sealed.contains(name))
}

pub fn is_class_abstract(name: &ClassIdentity) -> bool {
    if let Some(selected) = selected_projection() {
        if selected.classes.contains_key(name) {
            return selected.abstract_classes.contains(name);
        }
    }
    with_state(|state| state.abstract_classes.contains(name))
}

pub fn is_class_or_subclass(class_name: &ClassIdentity, ancestor_name: &ClassIdentity) -> bool {
    class_lineage_matches(class_name, ancestor_name, PartialEq::eq)
}

pub(crate) fn is_class_or_subclass_ignore_ascii_case(
    class_name: &ClassIdentity,
    ancestor_name: &ClassIdentity,
) -> bool {
    class_lineage_matches(
        class_name,
        ancestor_name,
        ClassIdentity::eq_ignore_ascii_case,
    )
}

fn class_lineage_matches(
    class_name: &ClassIdentity,
    ancestor_name: &ClassIdentity,
    equal: impl Fn(&ClassIdentity, &ClassIdentity) -> bool,
) -> bool {
    if equal(class_name, ancestor_name) {
        return true;
    }
    let selected = selected_projection();
    with_state(|state| {
        lineage::walk(class_name, |name| {
            effective_class(state, selected.as_deref(), name)
        })
        .ordered
        .iter()
        .any(|name| equal(name, ancestor_name))
    })
}

pub fn superclass_chain(class_name: &ClassIdentity) -> Option<Vec<ClassIdentity>> {
    let selected = selected_projection();
    with_state(|state| {
        effective_class(state, selected.as_deref(), class_name)?;
        Some(
            lineage::walk(class_name, |name| {
                effective_class(state, selected.as_deref(), name)
            })
            .ordered
            .into_iter()
            .skip(1)
            .cloned()
            .collect(),
        )
    })
}

pub fn lookup_property(
    class_name: &ClassIdentity,
    property: &MemberName,
) -> Option<(RuntimeProperty, ClassIdentity)> {
    lookup_member(class_name, |class| class.properties.get(property).cloned())
}

pub fn lookup_method(
    class_name: &ClassIdentity,
    method: &runmat_types::MethodName,
) -> Option<(RuntimeMethod, ClassIdentity)> {
    let selected = selected_projection();
    with_state(|state| {
        let lookup = |name: &ClassIdentity| effective_class(state, selected.as_deref(), name);
        let (owner, declaration) = lineage::method(class_name, method, lookup, false).ok()??;
        Some((declaration.clone(), owner.clone()))
    })
}

/// Decide whether a finite preview needs ordinary instance-method resolution.
/// The linear path can inspect existing definitions without scratch storage;
/// a branching legacy hierarchy needs the ordinary lineage resolver.
pub(crate) fn may_have_named_instance_method(class: &ClassIdentity, method: &str) -> bool {
    let selected = selected_projection();
    with_state(|state| {
        let maximum = state.classes.len().saturating_add(
            selected
                .as_ref()
                .map_or(0, |projection| projection.classes.len()),
        );
        let mut current = class;
        let mut nearest = None;
        for _ in 0..maximum {
            let Some(definition) = effective_class(state, selected.as_deref(), current) else {
                break;
            };
            if nearest.is_none() {
                nearest = definition
                    .methods
                    .get(method)
                    .map(|method| !method.is_static);
            }
            if nearest == Some(true) {
                return true;
            }
            match definition.parent.names.as_slice() {
                [] => break,
                [parent] => current = parent,
                _ => return true,
            }
        }
        nearest.unwrap_or(false)
    })
}

pub fn lookup_event(
    class_name: &ClassIdentity,
    event: &MemberName,
) -> Option<(EventDeclaration, ClassIdentity)> {
    lookup_member(class_name, |class| class.events.get(event).cloned())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventAccessKind {
    Listen,
    Notify,
}

pub fn event_accessible_from(
    event: &EventDeclaration,
    declaring_class: &ClassIdentity,
    caller_class: Option<&ClassIdentity>,
    kind: EventAccessKind,
) -> bool {
    let access = match kind {
        EventAccessKind::Listen => &event.attributes.listen_access,
        EventAccessKind::Notify => &event.attributes.notify_access,
    };
    match access {
        EventAccess::Public => true,
        EventAccess::Private => caller_class == Some(declaring_class),
        EventAccess::Protected => {
            caller_class.is_some_and(|caller| is_class_or_subclass(caller, declaring_class))
        }
        EventAccess::Classes(classes) => {
            caller_class.is_some_and(|caller| caller == declaring_class || classes.contains(caller))
        }
    }
}

pub fn lookup_bound_method(
    class_name: &ClassIdentity,
    method: &MethodName,
) -> Option<BoundRuntimeMethod> {
    let selected = selected_projection();
    with_state(|state| {
        let lookup = |name: &ClassIdentity| effective_class(state, selected.as_deref(), name);
        let (owner, _) = lineage::method(class_name, method, lookup, false).ok()??;
        match selected.as_deref() {
            Some(projection) if projection.classes.contains_key(owner) => projection
                .method_bindings
                .get(&(owner.clone(), method.clone())),
            _ => state.method_bindings.get(&(owner.clone(), method.clone())),
        }
        .cloned()
    })
}

fn bind_class_methods(
    classes: &HashMap<ClassIdentity, RegisteredRuntimeClass>,
    generation: ClassRegistryRevision,
) -> HashMap<(ClassIdentity, MethodName), BoundRuntimeMethod> {
    classes
        .values()
        .flat_map(|class| bind_methods_for_class_with_ownership(class, generation, None, true))
        .collect()
}

fn bind_methods_for_class_with<'a>(
    class: &'a RegisteredRuntimeClass,
    generation: ClassRegistryRevision,
    explicit: Option<&'a std::collections::HashMap<MethodName, runmat_value::BoundFunctionBinding>>,
) -> impl Iterator<Item = ((ClassIdentity, MethodName), BoundRuntimeMethod)> + 'a {
    bind_methods_for_class_with_ownership(class, generation, explicit, false)
}

fn bind_methods_for_class_with_ownership<'a>(
    class: &'a RegisteredRuntimeClass,
    generation: ClassRegistryRevision,
    explicit: Option<&'a std::collections::HashMap<MethodName, runmat_value::BoundFunctionBinding>>,
    runtime_owned: bool,
) -> impl Iterator<Item = ((ClassIdentity, MethodName), BoundRuntimeMethod)> + 'a {
    class.methods.values().cloned().map(move |declaration| {
        let method = declaration.name.clone();
        let bound_function = explicit.and_then(|bindings| bindings.get(&method)).cloned();
        let (callable, fallback) = if let Some(binding) = &bound_function {
            (
                CallableIdentity::BoundFunction(runmat_types::FunctionId(binding.function)),
                CallableFallbackPolicy::None,
            )
        } else if runtime_owned {
            runmat_builtins::builtin_callable_identity_by_name(declaration.function_name.trim())
                .map(|callable| (callable, CallableFallbackPolicy::None))
                .unwrap_or_else(|| resolve_method_callable(&class.name, &declaration))
        } else {
            resolve_method_callable(&class.name, &declaration)
        };
        let convention = if crate::object::protocol::ObjectProtocol::from_method(&method)
            .is_some_and(crate::object::protocol::ObjectProtocol::uses_standard_substruct)
        {
            RuntimeMethodCallingConvention::StandardSubstruct
        } else {
            RuntimeMethodCallingConvention::Direct
        };
        (
            (class.name.clone(), method),
            BoundRuntimeMethod {
                registry_generation: generation,
                declaration,
                declaring_class: class.name.clone(),
                callable,
                bound_function,
                fallback,
                convention,
            },
        )
    })
}

fn resolve_method_callable(
    owner: &ClassIdentity,
    method: &RuntimeMethod,
) -> (CallableIdentity, CallableFallbackPolicy) {
    let function_name = method.function_name.trim();
    if let Some(function) = crate::call::closures::resolve_method_semantic_function_id(
        owner,
        &method.name.0,
        function_name,
    ) {
        return (
            CallableIdentity::BoundFunction(runmat_types::FunctionId(function)),
            CallableFallbackPolicy::None,
        );
    }
    if let Some(callable) = runmat_builtins::builtin_callable_identity_by_name(function_name) {
        return (callable, CallableFallbackPolicy::None);
    }
    if function_name.is_empty() {
        return (
            crate::call::identity::external_qualified_identity(
                owner.display_name(),
                &method.name.0,
            ),
            CallableFallbackPolicy::ExternalBoundary,
        );
    }
    if function_name.contains('.') {
        return runtime_named_callable(function_name);
    }
    (
        crate::call::identity::external_qualified_identity(owner.display_name(), function_name),
        CallableFallbackPolicy::ExternalBoundary,
    )
}

fn runtime_named_callable(name: &str) -> (CallableIdentity, CallableFallbackPolicy) {
    if let Some(function) = crate::user_functions::resolve_semantic_function_by_name(name.trim()) {
        return (
            CallableIdentity::BoundFunction(runmat_types::FunctionId(function)),
            CallableFallbackPolicy::None,
        );
    }
    let segments: Vec<&str> = name.split('.').collect();
    if segments.len() > 1 && segments.iter().all(|segment| !segment.trim().is_empty()) {
        return (
            CallableIdentity::ExternalName(QualifiedName(
                segments
                    .into_iter()
                    .map(|segment| SymbolName(segment.trim().to_owned()))
                    .collect(),
            )),
            CallableFallbackPolicy::ExternalBoundary,
        );
    }
    (
        CallableIdentity::DynamicName(SymbolName(name.trim().to_owned())),
        CallableFallbackPolicy::RuntimeNameResolution,
    )
}

fn lookup_member<T>(
    class_name: &ClassIdentity,
    mut member: impl FnMut(&RegisteredRuntimeClass) -> Option<T>,
) -> Option<(T, ClassIdentity)> {
    let selected = selected_projection();
    with_state(|state| {
        let lookup = |name: &ClassIdentity| effective_class(state, selected.as_deref(), name);
        lineage::walk(class_name, lookup)
            .ordered
            .into_iter()
            .find_map(|name| member(lookup(name)?).map(|value| (value, name.clone())))
    })
}

pub(crate) fn enum_instance(
    class: &ClassIdentity,
    name: &str,
    revision: ClassRegistryRevision,
) -> Option<Value> {
    with_state(|state| {
        state
            .enum_instances
            .get(&(class.clone(), name.to_owned()))
            .filter(|(issued, _)| *issued == revision)
            .map(|(_, value)| value.clone())
    })
}

pub(crate) fn remember_enum_instance(
    class: &ClassIdentity,
    name: &str,
    revision: ClassRegistryRevision,
    value: Value,
) {
    ensure_gc_root_provider();
    mark_static_values_thread_active();
    with_state_mut(|state| {
        state
            .enum_instances
            .insert((class.clone(), name.to_owned()), (revision, value));
    });
}

pub fn get_static_property_value(class_name: &ClassIdentity, property: &str) -> Option<Value> {
    with_state(|state| {
        state
            .static_values
            .get(&(class_name.clone(), property.to_owned()))
            .cloned()
    })
}

pub fn set_static_property_value(class_name: &ClassIdentity, property: &str, value: Value) {
    ensure_gc_root_provider();
    mark_static_values_thread_active();
    with_state_mut(|state| {
        state
            .static_values
            .insert((class_name.clone(), property.to_owned()), value);
    });
}

fn selected_projection() -> Option<std::rc::Rc<SelectedClassProjection>> {
    crate::context::legacy::active()
        .and_then(|context| context.selected_class_projection().cloned())
}

fn effective_class<'a>(
    state: &'a RuntimeClassState,
    selected: Option<&'a SelectedClassProjection>,
    name: &ClassIdentity,
) -> Option<&'a RegisteredRuntimeClass> {
    selected
        .and_then(|projection| projection.classes.get(name))
        .or_else(|| state.classes.get(name))
}

fn with_state<R>(callback: impl FnOnce(&RuntimeClassState) -> R) -> R {
    if let Some(context) = crate::context::legacy::active() {
        callback(&context.state().classes.borrow())
    } else {
        FALLBACK_STATE.with(|state| callback(&state.borrow()))
    }
}

fn with_state_mut<R>(callback: impl FnOnce(&mut RuntimeClassState) -> R) -> R {
    if let Some(context) = crate::context::legacy::active() {
        callback(&mut context.state().classes.borrow_mut())
    } else {
        FALLBACK_STATE.with(|state| callback(&mut state.borrow_mut()))
    }
}

pub fn set_static_property_value_in_owner(
    class_name: &ClassIdentity,
    property: &str,
    value: Value,
) -> Result<(), String> {
    let Some((_, owner)) = lookup_property(class_name, &MemberName::from(property)) else {
        return Err(format!("Unknown static property '{class_name}.{property}'"));
    };
    set_static_property_value(&owner, property, value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_CLASS_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_class_name(prefix: &str) -> ClassIdentity {
        ClassIdentity::from(format!(
            "{prefix}_{}",
            TEST_CLASS_COUNTER.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn empty_class(name: ClassIdentity, parent: Option<ClassIdentity>) -> RuntimeClass {
        RuntimeClass {
            display: None,
            events: Default::default(),
            name,
            parent,
            properties: HashMap::new(),
            methods: HashMap::new(),
        }
    }

    fn class_with_method(name: ClassIdentity, method: &str, function: &str) -> RuntimeClass {
        let mut class = empty_class(name, None);
        let declaration = RuntimeMethod {
            display: None,
            name: method.into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: function.into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        };
        class.methods.insert(declaration.name.clone(), declaration);
        class
    }

    #[test]
    fn builtin_class_issuance_is_session_owned_and_replacement_revokes_it() {
        use crate::context::{RuntimeContext, RuntimeContextGuard};
        use crate::execution::RuntimeExecutionService;
        use std::rc::Rc;

        const CLASS: StaticClassIdentity = StaticClassIdentity::new("ClassProductBuiltinFixture");
        let class = CLASS.owned();
        let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        {
            let _scope = RuntimeContextGuard::enter(first.clone());
            register_builtin_class(CLASS, empty_class(class.clone(), None));
            let issued = issue_builtin_class_in_context(&first, &class).expect("issued builtin");
            assert!(issued.is_current_in_context(&first));
            assert!(!issued.is_current_in_context(&second));

            register_class(empty_class(class.clone(), None));
            assert!(!issued.is_current_in_context(&first));
            register_builtin_class(CLASS, empty_class(class.clone(), None));
            let replacement = issue_builtin_class_in_context(&first, &class).expect("reissued");
            assert!(replacement.is_current_in_context(&first));
            assert!(!issued.is_current_in_context(&first));
            let shadow = prepare_selected_class_projection(vec![CheckedClassRegistration {
                class: empty_class(class.clone(), None),
                method_bindings: HashMap::new(),
                is_sealed: false,
                is_abstract: false,
                enumerations: Vec::new(),
            }])
            .expect("selected shadow");
            let selected = first.clone().with_selected_class_projection(shadow);
            assert!(!replacement.is_current_in_context(&selected));
            assert!(issue_builtin_class_in_context(&selected, &class).is_none());
            register_checked_class(empty_class(class.clone(), None), false, false, Vec::new())
                .expect("checked replacement");
            assert!(!replacement.is_current_in_context(&first));
        }
        assert!(issue_builtin_class_in_context(&second, &class).is_none());
    }

    #[test]
    fn runtime_owned_methods_bind_builtin_without_capturing_same_named_user_function() {
        use crate::call::descriptor::{CallableCallKind, CallableDescriptor};
        use crate::context::{RuntimeContext, RuntimeContextGuard};
        use crate::execution::RuntimeExecutionService;
        use futures::executor::block_on;
        use std::{rc::Rc, sync::Arc};

        const CLASS: StaticClassIdentity = StaticClassIdentity::new("BuiltinMethodBindingFixture");
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let _scope = RuntimeContextGuard::enter(runtime.clone());
        let _resolver =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                matches!(name, "isnumeric" | "userOnlyBindingFixture").then_some(973)
            })))
            .unwrap();
        let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
            |function, _, requested| {
                assert_eq!(function, 973);
                assert_eq!(requested, 1);
                Box::pin(async {
                    crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                        71.,
                    ))
                })
            },
        )))
        .unwrap();
        let mut definition = class_with_method(CLASS.owned(), "probe", "isnumeric");
        let callback = class_with_method(CLASS.owned(), "callback", "userOnlyBindingFixture");
        definition.methods.extend(callback.methods);
        register_builtin_class(CLASS, definition.clone());
        let bound = lookup_bound_method(&CLASS.owned(), &"probe".into()).unwrap();
        assert_eq!(
            bound.callable,
            runmat_builtins::builtin_callable_identity_by_name("isnumeric").unwrap()
        );
        assert_eq!(bound.fallback, CallableFallbackPolicy::None);
        let callback = lookup_bound_method(&CLASS.owned(), &"callback".into()).unwrap();
        assert_eq!(
            callback.callable,
            CallableIdentity::BoundFunction(runmat_types::FunctionId(973)),
            "non-builtin fallback is unchanged"
        );
        let receiver = Value::Object(runmat_value::ObjectInstance::new(CLASS));
        let actual = block_on(
            crate::object::dispatch::call_object_named_method_with_outputs(
                receiver.clone(),
                "probe".into(),
                vec![],
                1,
            ),
        )
        .unwrap()
        .try_into_single()
        .unwrap();
        assert_eq!(actual.value(), &Value::Bool(false));
        // Ordinary user-name selection retains its existing precedence.
        let ordinary = CallableDescriptor::resolved(
            CallableIdentity::DynamicName(SymbolName("isnumeric".into())),
            vec![Value::Num(2.)],
            1,
            CallableFallbackPolicy::RuntimeNameResolution,
            CallableCallKind::Direct,
        );
        let actual = block_on(
            crate::call::descriptor::execute_callable_descriptor_in_context(&runtime, ordinary),
        )
        .unwrap()
        .try_into_single()
        .unwrap();
        assert_eq!(actual.value(), &Value::Num(71.));
        // A source registration deliberately restores source method resolution.
        register_class(definition);
        let actual = block_on(
            crate::object::dispatch::call_object_named_method_with_outputs(
                receiver,
                "probe".into(),
                vec![],
                1,
            ),
        )
        .unwrap()
        .try_into_single()
        .unwrap();
        assert_eq!(actual.value(), &Value::Num(71.));
    }

    #[test]
    fn events_inherit_and_follow_republication_without_stale_membership() {
        let parent = unique_class_name("event_parent");
        let child = unique_class_name("event_child");
        let mut definition = empty_class(parent.clone(), Some(standard::HANDLE.owned()));
        let event = EventDeclaration {
            name: MemberName::from("Changed"),
            attributes: runmat_types::EventAttributes {
                is_hidden: true,
                listen_access: EventAccess::Protected,
                notify_access: EventAccess::Private,
            },
            declared_attributes: Vec::new(),
            span: Default::default(),
        };
        definition.events.insert(event.name.clone(), event.clone());
        register_class(definition);
        register_class(empty_class(child.clone(), Some(parent.clone())));
        let (found, owner) = lookup_event(&child, &MemberName::from("Changed")).unwrap();
        assert_eq!(owner, parent);
        assert_eq!(found, event);
        assert!(lookup_event(&child, &MemberName::from("Missing")).is_none());
        assert!(event_accessible_from(
            &found,
            &owner,
            Some(&child),
            EventAccessKind::Listen
        ));
        assert!(!event_accessible_from(
            &found,
            &owner,
            Some(&child),
            EventAccessKind::Notify
        ));
        assert!(event_accessible_from(
            &found,
            &owner,
            Some(&owner),
            EventAccessKind::Notify
        ));
        assert!(!event_accessible_from(
            &found,
            &owner,
            None,
            EventAccessKind::Listen
        ));
        let mut listed = found.clone();
        let admitted = unique_class_name("event_friend");
        listed.attributes.listen_access = EventAccess::Classes(vec![admitted.clone()]);
        assert!(event_accessible_from(
            &listed,
            &owner,
            Some(&admitted),
            EventAccessKind::Listen
        ));
        assert!(!event_accessible_from(
            &listed,
            &owner,
            Some(&child),
            EventAccessKind::Listen
        ));

        let before = class_registry_generation();
        register_class(empty_class(owner.clone(), Some(standard::HANDLE.owned())));
        let after = class_registry_generation();
        let (ClassRegistryRevision::Current(before), ClassRegistryRevision::Current(after)) =
            (before, after)
        else {
            panic!("ordinary class registration must advance the current registry")
        };
        assert!(after > before);
        assert!(lookup_event(&child, &MemberName::from("Changed")).is_none());
    }

    #[test]
    fn standard_event_data_exposes_private_set_source_fields() {
        let class = get_class(&standard::EVENT_DATA.owned()).expect("standard EventData");
        assert_eq!(class.parent.names, vec![standard::HANDLE.owned()]);
        for name in ["Source", "EventName"] {
            let (property, owner) =
                lookup_property(&standard::EVENT_DATA.owned(), &MemberName::from(name)).unwrap();
            assert_eq!(owner, standard::EVENT_DATA.owned());
            assert_eq!(property.get_access, MemberAccess::Public);
            assert_eq!(property.set_access, MemberAccess::Private);
        }
    }

    #[test]
    fn legacy_function_spelling_only_grants_an_unambiguous_typed_caller() {
        let function = format!(
            "shared_protocol_impl_{}",
            TEST_CLASS_COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let first = unique_class_name("caller_first");
        register_class(class_with_method(first.clone(), "subsref", &function));
        assert_eq!(
            caller_method_for_function(&function),
            Some((first, MethodName::from("subsref")))
        );

        let second = unique_class_name("caller_second");
        register_class(class_with_method(second, "subsref", &function));
        assert_eq!(caller_method_for_function(&function), None);
        assert_eq!(class_context_for_function(&function), None);
    }

    #[test]
    fn primitives_and_inheritance_are_session_local_and_resolvable() {
        let uint64 = runmat_types::standard::UINT64.owned();
        let dynamicprops = ClassIdentity::from("dynamicprops");
        let handle = runmat_types::standard::HANDLE.owned();
        assert_eq!(
            lookup_method(&uint64, &runmat_types::MethodName::from("zeros"))
                .unwrap()
                .0
                .function_name,
            "zeros"
        );
        assert!(is_class_or_subclass(&dynamicprops, &handle));
        assert_eq!(superclass_chain(&dynamicprops), Some(vec![handle]));
    }

    #[test]
    fn every_primitive_exposes_class_preserving_static_zeros_binding() {
        for name in [
            standard::DOUBLE,
            standard::SINGLE,
            standard::LOGICAL,
            standard::INT8,
            standard::INT16,
            standard::INT32,
            standard::INT64,
            standard::UINT8,
            standard::UINT16,
            standard::UINT32,
            standard::UINT64,
        ] {
            let identity = name.owned();
            let (method, owner) =
                lookup_method(&identity, &runmat_types::MethodName::from("zeros")).unwrap();
            assert_eq!(owner.display_name(), name.display_name());
            assert!(method.is_static);
            assert_eq!(method.function_name, "zeros");
            assert_eq!(
                method
                    .implicit_class_argument
                    .as_ref()
                    .map(ClassIdentity::display_name),
                Some(name.display_name())
            );
        }
        let (gpu_zeros, owner) = lookup_method(
            &standard::GPU_ARRAY.owned(),
            &runmat_types::MethodName::from("zeros"),
        )
        .unwrap();
        assert_eq!(owner, standard::GPU_ARRAY.owned());
        assert!(gpu_zeros.is_static);
        assert_eq!(gpu_zeros.function_name, "zeros");
        assert_eq!(gpu_zeros.implicit_class_argument, Some(owner));
    }

    #[test]
    fn superclass_chain_is_nearest_first_and_handles_missing_parents_and_cycles() {
        let grand = unique_class_name("grand");
        let parent = unique_class_name("parent");
        let child = unique_class_name("child");
        register_class(empty_class(grand.clone(), None));
        register_class(empty_class(parent.clone(), Some(grand.clone())));
        register_class(empty_class(child.clone(), Some(parent.clone())));
        assert_eq!(
            superclass_chain(&child),
            Some(vec![parent.clone(), grand.clone()])
        );
        assert_eq!(superclass_chain(&grand), Some(Vec::new()));
        assert_eq!(
            superclass_chain(&ClassIdentity::from("missing-class")),
            None
        );

        let orphan = unique_class_name("orphan");
        let missing_parent = unique_class_name("missing_parent");
        register_class(empty_class(orphan.clone(), Some(missing_parent.clone())));
        assert_eq!(superclass_chain(&orphan), Some(vec![missing_parent]));

        let first = unique_class_name("cycle_first");
        let second = unique_class_name("cycle_second");
        register_class(empty_class(first.clone(), Some(second.clone())));
        register_class(empty_class(second.clone(), Some(first.clone())));
        assert_eq!(superclass_chain(&first), Some(vec![second]));
        assert!(!is_class_or_subclass(
            &first,
            &ClassIdentity::from("missing-ancestor")
        ));
    }

    #[test]
    fn inherited_method_and_property_lookup_terminate_on_cycles() {
        let parent = unique_class_name("lookup_parent");
        let child = unique_class_name("lookup_child");
        let mut parent_class = empty_class(parent.clone(), None);
        parent_class.methods.insert(
            "parentOnly".into(),
            RuntimeMethod {
                display: None,
                name: "parentOnly".into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: "parentOnly_impl".into(),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        );
        parent_class.properties.insert(
            "parentFlag".into(),
            RuntimeProperty {
                display: None,
                name: "parentFlag".into(),
                is_static: false,
                is_constant: false,
                is_dependent: false,
                get_access: MemberAccess::Public,
                set_access: MemberAccess::Public,
                default_value: None,
            },
        );
        register_class(parent_class);
        register_class(empty_class(child.clone(), Some(parent.clone())));
        assert_eq!(
            lookup_method(&child, &runmat_types::MethodName::from("parentOnly"))
                .unwrap()
                .1,
            parent
        );
        assert_eq!(
            lookup_property(&child, &MemberName::from("parentFlag"))
                .unwrap()
                .0
                .name,
            MemberName::from("parentFlag")
        );

        let first = unique_class_name("lookup_cycle_first");
        let second = unique_class_name("lookup_cycle_second");
        register_class(empty_class(first.clone(), Some(second.clone())));
        register_class(empty_class(second, Some(first.clone())));
        assert!(lookup_method(&first, &runmat_types::MethodName::from("missing")).is_none());
        assert!(lookup_property(&first, &MemberName::from("missing")).is_none());
    }

    #[test]
    fn modifiers_enumerations_and_inherited_static_values_share_one_registry_owner() {
        let parent = unique_class_name("state_parent");
        let child = unique_class_name("state_child");
        let mut parent_class = empty_class(parent.clone(), None);
        parent_class.properties.insert(
            "Count".into(),
            RuntimeProperty {
                display: None,
                name: "Count".into(),
                is_static: true,
                is_constant: false,
                is_dependent: false,
                get_access: MemberAccess::Public,
                set_access: MemberAccess::Private,
                default_value: Some(Value::Num(0.0)),
            },
        );
        register_class_with_modifiers(parent_class, true, true);
        register_class(empty_class(child.clone(), Some(parent.clone())));
        register_class_enumerations(&parent, ["Ready".to_owned(), "Done".to_owned()]);

        assert!(is_class_sealed(&parent));
        assert!(is_class_abstract(&parent));
        assert!(class_has_enumeration_member(&parent, "Ready"));
        assert!(!class_has_enumeration_member(&parent, "Missing"));
        set_static_property_value_in_owner(&child, "Count", Value::Num(7.0)).unwrap();
        assert_eq!(
            get_static_property_value(&parent, "Count"),
            Some(Value::Num(7.0))
        );
        assert_eq!(get_static_property_value(&child, "Count"), None);
        assert!(set_static_property_value_in_owner(&child, "Missing", Value::Num(1.0)).is_err());
    }
}
