use crate::{FunctionId, FunctionModifiers};
use runmat_types::{ExternalClassDeclaration, ProgramSourceId};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Read-only compiler view of an existing workspace name-to-slot index.
///
/// The compiler never owns or mutates this index. Keeping the interface
/// callback-based lets operation-admitted workspace metadata participate
/// without first detaching every name into a second `HashMap`.
pub trait WorkspaceBindingView {
    fn len(&self) -> usize;

    fn get(&self, name: &str) -> Option<usize>;

    fn visit(&self, visitor: &mut dyn FnMut(&str, usize));

    /// Visit in deterministic `(slot, name)` order. Implementations may use
    /// transient compiler scratch, but must not detach or retain the names.
    fn visit_in_slot_order(&self, visitor: &mut dyn FnMut(&str, usize));

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl WorkspaceBindingView for HashMap<String, usize> {
    fn len(&self) -> usize {
        HashMap::len(self)
    }

    fn get(&self, name: &str) -> Option<usize> {
        HashMap::get(self, name).copied()
    }

    fn visit(&self, visitor: &mut dyn FnMut(&str, usize)) {
        for (name, slot) in self {
            visitor(name, *slot);
        }
    }

    fn visit_in_slot_order(&self, visitor: &mut dyn FnMut(&str, usize)) {
        let mut ordered = self.iter().collect::<Vec<_>>();
        ordered.sort_unstable_by(|(left_name, left_slot), (right_name, right_slot)| {
            (**left_slot, left_name.as_str()).cmp(&(**right_slot, right_name.as_str()))
        });
        for (name, slot) in ordered {
            visitor(name, *slot);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionOutputArity {
    pub fixed_outputs: usize,
    pub has_varargout: bool,
}

impl FunctionOutputArity {
    pub fn new(fixed_outputs: usize, has_varargout: bool) -> Self {
        Self {
            fixed_outputs,
            has_varargout,
        }
    }

    pub fn from_declared_outputs(outputs: &[String]) -> Self {
        Self {
            fixed_outputs: outputs
                .iter()
                .filter(|output| output.as_str() != "varargout")
                .count(),
            has_varargout: outputs.iter().any(|output| output.as_str() == "varargout"),
        }
    }

    pub fn is_declared_zero_output(self) -> bool {
        self.fixed_outputs == 0 && !self.has_varargout
    }
}

pub struct LoweringContext<'a> {
    pub variables: &'a dyn WorkspaceBindingView,
    pub function_modifiers: &'a HashMap<FunctionId, FunctionModifiers>,
    /// Late resolution for one function must leave its siblings unchanged.
    pub scoped_functions: Option<(FunctionId, &'a HashMap<String, FunctionId>)>,
    pub bound_functions: &'a HashMap<String, FunctionId>,
    pub function_output_arities: &'a HashMap<FunctionId, FunctionOutputArity>,
    pub project_scripts: &'a HashSet<String>,
    pub known_project_symbols: &'a HashSet<String>,
    pub project_symbol_aliases: &'a HashMap<String, String>,
    pub private_function_owners: &'a HashMap<String, String>,
    pub private_function_aliases: &'a HashMap<String, HashMap<String, String>>,
    pub runmat_extensions_enabled: bool,
    pub top_level_await_enabled: bool,
    pub external_class_declarations: &'a [ExternalClassDeclaration],
    /// Callable names supplied by the selected frontend. A name is only a
    /// zero-argument syntax hint; execution still selects its normal binding.
    pub selected_bare_calls: &'a [runmat_builtins::BuiltinCatalogIdentity],
    /// Top-level statement ordinals for each class and its separate method file.
    pub class_folder_methods: &'a [(usize, usize)],
    /// Deterministic source ordinal for each top-level statement. Empty uses
    /// the ordinary single-source lowering contract.
    pub top_level_sources: &'a [ProgramSourceId],
    /// Explicit primary source for a compiler-owned program. Generic
    /// source-less embedding retains the historical None contract.
    pub primary_source: Option<ProgramSourceId>,
    /// The caller admitted the primary source as interactive text, with
    /// session-visible root declarations rather than file-local helpers.
    pub repl_submission: bool,
}

impl<'a> LoweringContext<'a> {
    pub fn new(variables: &'a dyn WorkspaceBindingView) -> Self {
        Self {
            variables,
            function_modifiers: empty_function_modifiers(),
            scoped_functions: None,
            bound_functions: empty_bound_functions(),
            function_output_arities: empty_function_output_arities(),
            project_scripts: empty_project_symbols(),
            known_project_symbols: empty_project_symbols(),
            project_symbol_aliases: empty_project_symbol_aliases(),
            private_function_owners: empty_private_function_owners(),
            private_function_aliases: empty_private_function_aliases(),
            runmat_extensions_enabled: true,
            top_level_await_enabled: true,
            external_class_declarations: &[],
            selected_bare_calls: &[],
            top_level_sources: &[],
            class_folder_methods: &[],
            primary_source: None,
            repl_submission: false,
        }
    }

    pub fn with_scoped_functions(
        mut self,
        owner: Option<FunctionId>,
        names: &'a HashMap<String, FunctionId>,
    ) -> Self {
        self.scoped_functions = owner.map(|id| (id, names));
        self
    }

    pub fn with_bound_functions(
        mut self,
        bound_functions: &'a HashMap<String, FunctionId>,
    ) -> Self {
        self.bound_functions = bound_functions;
        self
    }

    pub fn with_function_modifiers(
        mut self,
        modifiers: &'a HashMap<FunctionId, FunctionModifiers>,
    ) -> Self {
        self.function_modifiers = modifiers;
        self
    }

    pub fn with_function_output_arities(
        mut self,
        arities: &'a HashMap<FunctionId, FunctionOutputArity>,
    ) -> Self {
        self.function_output_arities = arities;
        self
    }

    pub fn with_project_scripts(mut self, scripts: &'a HashSet<String>) -> Self {
        self.project_scripts = scripts;
        self
    }

    pub fn with_known_project_symbols(mut self, symbols: &'a HashSet<String>) -> Self {
        self.known_project_symbols = symbols;
        self
    }

    pub fn with_project_symbol_aliases(mut self, aliases: &'a HashMap<String, String>) -> Self {
        self.project_symbol_aliases = aliases;
        self
    }

    pub fn with_private_functions(
        mut self,
        owners: &'a HashMap<String, String>,
        aliases: &'a HashMap<String, HashMap<String, String>>,
    ) -> Self {
        self.private_function_owners = owners;
        self.private_function_aliases = aliases;
        self
    }

    pub fn with_runmat_extensions_enabled(mut self, enabled: bool) -> Self {
        self.runmat_extensions_enabled = enabled;
        self
    }

    pub fn with_top_level_await_enabled(mut self, enabled: bool) -> Self {
        self.top_level_await_enabled = enabled;
        self
    }

    pub fn with_external_class_declarations(
        mut self,
        declarations: &'a [ExternalClassDeclaration],
    ) -> Self {
        self.external_class_declarations = declarations;
        self
    }

    pub fn with_selected_bare_calls(
        mut self,
        names: &'a [runmat_builtins::BuiltinCatalogIdentity],
    ) -> Self {
        self.selected_bare_calls = names;
        self
    }

    pub fn with_class_folder_methods(mut self, pairs: &'a [(usize, usize)]) -> Self {
        self.class_folder_methods = pairs;
        self
    }

    pub fn with_top_level_sources(mut self, sources: &'a [ProgramSourceId]) -> Self {
        self.top_level_sources = sources;
        self
    }

    pub fn with_primary_source(mut self, source: ProgramSourceId) -> Self {
        self.primary_source = Some(source);
        self
    }

    pub fn with_repl_submission(mut self, enabled: bool) -> Self {
        self.repl_submission = enabled;
        self
    }

    pub fn empty() -> Self {
        static EMPTY_VARS: OnceLock<HashMap<String, usize>> = OnceLock::new();
        Self {
            variables: EMPTY_VARS.get_or_init(HashMap::new),
            function_modifiers: empty_function_modifiers(),
            scoped_functions: None,
            bound_functions: empty_bound_functions(),
            function_output_arities: empty_function_output_arities(),
            project_scripts: empty_project_symbols(),
            known_project_symbols: empty_project_symbols(),
            project_symbol_aliases: empty_project_symbol_aliases(),
            private_function_owners: empty_private_function_owners(),
            private_function_aliases: empty_private_function_aliases(),
            runmat_extensions_enabled: true,
            top_level_await_enabled: true,
            external_class_declarations: &[],
            selected_bare_calls: &[],
            top_level_sources: &[],
            class_folder_methods: &[],
            primary_source: None,
            repl_submission: false,
        }
    }
}

fn empty_bound_functions() -> &'static HashMap<String, FunctionId> {
    static EMPTY_SEMANTIC_FUNCS: OnceLock<HashMap<String, FunctionId>> = OnceLock::new();
    EMPTY_SEMANTIC_FUNCS.get_or_init(HashMap::new)
}

fn empty_function_output_arities() -> &'static HashMap<FunctionId, FunctionOutputArity> {
    static EMPTY_FUNCTION_OUTPUT_ARITIES: OnceLock<HashMap<FunctionId, FunctionOutputArity>> =
        OnceLock::new();
    EMPTY_FUNCTION_OUTPUT_ARITIES.get_or_init(HashMap::new)
}

fn empty_project_symbols() -> &'static HashSet<String> {
    static EMPTY_PROJECT_SYMBOLS: OnceLock<HashSet<String>> = OnceLock::new();
    EMPTY_PROJECT_SYMBOLS.get_or_init(HashSet::new)
}

fn empty_project_symbol_aliases() -> &'static HashMap<String, String> {
    static EMPTY_PROJECT_SYMBOL_ALIASES: OnceLock<HashMap<String, String>> = OnceLock::new();
    EMPTY_PROJECT_SYMBOL_ALIASES.get_or_init(HashMap::new)
}

fn empty_private_function_owners() -> &'static HashMap<String, String> {
    static EMPTY_PRIVATE_FUNCTION_OWNERS: OnceLock<HashMap<String, String>> = OnceLock::new();
    EMPTY_PRIVATE_FUNCTION_OWNERS.get_or_init(HashMap::new)
}

fn empty_private_function_aliases() -> &'static HashMap<String, HashMap<String, String>> {
    static EMPTY_PRIVATE_FUNCTION_ALIASES: OnceLock<HashMap<String, HashMap<String, String>>> =
        OnceLock::new();
    EMPTY_PRIVATE_FUNCTION_ALIASES.get_or_init(HashMap::new)
}

fn empty_function_modifiers() -> &'static HashMap<FunctionId, FunctionModifiers> {
    static EMPTY: OnceLock<HashMap<FunctionId, FunctionModifiers>> = OnceLock::new();
    EMPTY.get_or_init(HashMap::new)
}
