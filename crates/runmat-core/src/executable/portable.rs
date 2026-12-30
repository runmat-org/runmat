use serde::Serialize;

use super::ExecutableUnit;

#[path = "portable/parallel.rs"]
mod parallel;
#[cfg(test)]
#[path = "portable/ordered_tests.rs"]
mod ordered_tests;

pub(super) const SOURCE_MAP_SCHEMA_VERSION: u16 = 2;

#[derive(Serialize)]
struct PortableSourceMap<'a> {
    entries: Vec<PortableSourceEntry<'a>>,
}

#[derive(Serialize)]
struct PortableSourceEntry<'a> {
    source_id: runmat_types::ProgramSourceId,
    owner_identity: &'a str,
    relative_path: &'a str,
    content_revision: &'a runmat_execution::Digest,
    display_name: &'a str,
    text: &'a str,
}

impl ExecutableUnit {
    /// Publish the compiler's typed primary-source role consistently across
    /// interactive, precompiled and deferred graph products.
    pub(crate) fn portable_primary_source_envelope(
        &self,
        current: &std::collections::HashSet<runmat_hir::FunctionId>,
        primary: Option<runmat_types::ProgramSourceId>,
        interop: runmat_types::InteropManifest,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        let selection = super::SourceProductSelection::classify(self, current, primary)?;
        selection.envelope(self, current, primary, interop)
    }

    /// Static imports are owned by this exact executable slice, not copied
    /// wholesale from an imported compiler product's optional contracts.
    pub(crate) fn portable_primary_source_envelope_with_static_imports(
        &self,
        current: &std::collections::HashSet<runmat_hir::FunctionId>,
        primary: Option<runmat_types::ProgramSourceId>,
        interop: runmat_types::InteropManifest,
        imports: Vec<runmat_execution::executable::ExecutableStaticImport>,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        with_static_imports(
            self.portable_primary_source_envelope(current, primary, interop)?,
            imports,
        )
    }

    pub fn portable_envelope(&self) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        self.portable_envelope_for(None)
    }

    /// Build the complete product with an optional explicitly selected function.
    /// A missing explicit primary-source function is an error. Implicit
    /// selection uses the compiler's typed primary-source product role.
    pub fn portable_envelope_for(
        &self,
        preferred_function: Option<&str>,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        self.portable_envelope_for_with_interop(
            preferred_function,
            runmat_types::InteropManifest::empty(),
        )
    }

    /// Resolve the canonical compiled entrypoint without requiring portable
    /// serialization. Local invocation must not acquire a transport requirement.
    pub fn entrypoint_identity(
        &self,
        preferred_function: Option<&str>,
    ) -> Result<
        (
            runmat_execution::ExecutableEntrypointKind,
            Option<runmat_types::ProgramFunctionId>,
        ),
        String,
    > {
        match super::portable_entrypoint::resolve(self, preferred_function)? {
            super::portable_entrypoint::PortableEntrypoint::Callable { kind, function, .. } => {
                Ok((kind, Some(function)))
            }
            super::portable_entrypoint::PortableEntrypoint::DeclarationOnly(_) => Ok((
                runmat_execution::ExecutableEntrypointKind::DeclarationOnly,
                None,
            )),
        }
    }

    /// Publish a dynamically selected class source through its unique typed
    /// primary constructor body, not through an unqualified filename alias.
    pub(crate) fn portable_envelope_for_constructor_source(
        &self,
        class: &runmat_types::ClassIdentity,
        primary_source: runmat_types::ProgramSourceId,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        self.portable_envelope_with_entrypoint(
            runmat_types::InteropManifest::empty(),
            None,
            |unit| {
                super::portable_entrypoint::resolve_constructor_source(unit, class, primary_source)
            },
        )
    }

    pub(crate) fn portable_envelope_for_declaration_source(
        &self,
        class: &runmat_types::ClassIdentity,
        primary_source: runmat_types::ProgramSourceId,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        self.portable_envelope_with_entrypoint(
            runmat_types::InteropManifest::empty(),
            None,
            |unit| {
                super::portable_entrypoint::resolve_declaration_source(unit, class, primary_source)
            },
        )
    }

    /// Build a complete product with an explicit foreign-interoperability
    /// contract. Package and adapter composition use this entrypoint once
    /// foreign requirements have been resolved; ordinary source compilation
    /// records the deterministic empty contract.
    pub fn portable_envelope_for_with_interop(
        &self,
        preferred_function: Option<&str>,
        interop: runmat_types::InteropManifest,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        self.portable_envelope_with_entrypoint(interop, None, |unit| {
            super::portable_entrypoint::resolve(unit, preferred_function)
        })
    }

    /// Keep the closure's lexical owners in its revision for authentication.
    /// The script and siblings remain excluded. Only the requested closure
    /// can be the entrypoint, even when a parent has a lower function ID.
    pub(crate) fn portable_envelope_for_pending_closure(
        &self,
        function: runmat_hir::FunctionId,
        included: &std::collections::HashSet<runmat_hir::FunctionId>,
        primary_source: runmat_types::ProgramSourceId,
        interop: runmat_types::InteropManifest,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        let entry = std::collections::HashSet::from([function]);
        self.portable_envelope_with_entrypoint_mode(interop, Some(included), false, |unit| {
            super::portable_entrypoint::resolve_current_definition(unit, &entry, primary_source)
        })
    }

    pub(crate) fn portable_declaration_envelope_with_interop(
        &self,
        class: &runmat_types::ClassIdentity,
        primary_source: runmat_types::ProgramSourceId,
        interop: runmat_types::InteropManifest,
        included: &std::collections::HashSet<runmat_hir::FunctionId>,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        self.portable_envelope_with_entrypoint(interop, Some(included), |unit| {
            super::portable_entrypoint::resolve_declaration_source(unit, class, primary_source)
        })
    }

    /// Build the complete product with an exact semantic function selected as its entrypoint.
    pub fn portable_envelope_for_function(
        &self,
        function: runmat_types::ProgramFunctionId,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        let origin = runmat_execution::FunctionBindingOrigin::from_revision(
            &self.revision().program_revision,
            function,
        )
        .map_err(|e| e.to_string())?;
        let function = self
            .local_function_for_origin(origin)?
            .ok_or("executable does not own the selected portable callable")?;
        let name = self
            .functions()
            .get(function)
            .ok_or_else(|| format!("executable does not define function {}", function.0))?
            .display_name
            .clone();
        self.portable_envelope_for_selection(Some((name, function)))
    }

    /// Complete product including the flat original dependency inventory.
    /// `None` selects the script entrypoint.
    pub(super) fn portable_envelope_for_selection(
        &self,
        selected: Option<(String, runmat_hir::FunctionId)>,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        let local = self.portable_local_envelope_for_selection(selected)?;
        runmat_execution::ExecutableUnitEnvelope::with_dependencies(
            local.manifest,
            local.payloads,
            self.portable_dependency_products()?,
        )
        .map_err(|error| error.to_string())
    }

    /// This unit's own product, without its original dependency inventory.
    pub(super) fn portable_local_envelope_for_selection(
        &self,
        selected: Option<(String, runmat_hir::FunctionId)>,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        // A standalone Core product conserves the compiler's inherited
        // projections and carries their original products in its dependency
        // inventory. Selected Graph products use explicit body/import slices.
        let included = self.functions().functions.keys().copied().collect();
        let mut envelope = self.portable_local_envelope_with_entrypoint_mode(
            runmat_types::InteropManifest::empty(),
            Some(&included),
            true,
            |unit| match selected {
                Some((name, function)) => {
                    super::portable_entrypoint::resolve_compiled_function_with_label(
                        unit, function, &name,
                    )
                }
                None => super::portable_entrypoint::script_entrypoint(unit),
            },
        )?;
        // This complete compiler product deliberately includes inherited
        // projections. Its executable sites still belong only to this
        // product's script/current bodies, and keep the compiler's exact
        // selected imports even though body selection was explicit above.
        if !self.original_static_imports().is_empty() {
            envelope.manifest.optional_sections.push(
                runmat_execution::executable::static_import_section(
                    self.original_static_imports().to_vec(),
                )
                .map_err(|error| error.to_string())?,
            );
            envelope
                .manifest
                .optional_sections
                .sort_by(|left, right| left.name.cmp(&right.name));
        }
        Ok(envelope)
    }

    pub(super) fn portable_envelope_with_entrypoint(
        &self,
        interop: runmat_types::InteropManifest,
        included: Option<&std::collections::HashSet<runmat_hir::FunctionId>>,
        resolve: impl FnOnce(&Self) -> Result<super::portable_entrypoint::PortableEntrypoint, String>,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        self.portable_envelope_with_entrypoint_mode(interop, included, true, resolve)
    }

    fn portable_envelope_with_entrypoint_mode(
        &self,
        interop: runmat_types::InteropManifest,
        included: Option<&std::collections::HashSet<runmat_hir::FunctionId>>,
        include_script: bool,
        resolve: impl FnOnce(&Self) -> Result<super::portable_entrypoint::PortableEntrypoint, String>,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        let local = self.portable_local_envelope_with_entrypoint_mode(
            interop,
            included,
            include_script,
            resolve,
        )?;
        runmat_execution::ExecutableUnitEnvelope::with_dependencies(
            local.manifest,
            local.payloads,
            self.portable_dependency_products()?,
        )
        .map_err(|error| error.to_string())
    }

    fn portable_local_envelope_with_entrypoint_mode(
        &self,
        interop: runmat_types::InteropManifest,
        included: Option<&std::collections::HashSet<runmat_hir::FunctionId>>,
        include_script: bool,
        resolve: impl FnOnce(&Self) -> Result<super::portable_entrypoint::PortableEntrypoint, String>,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        // A session compilation may retain earlier bodies for analysis and
        // direct invocation. They belong to their own selected products, not
        // to this primary V3 envelope. Explicit graph callers provide their
        // own body selection and attach their own issued import section.
        let automatic_selection = included
            .is_none()
            .then(|| self.portable_selection())
            .flatten();
        let included = included.or_else(|| automatic_selection.map(|(current, _)| current));
        let selected_scope = if include_script {
            None
        } else {
            let included = included.ok_or("function-only product has no selected roots")?;
            let roots = included.iter().copied().collect();
            let names = runmat_mir::analysis::ReachabilityNames {
                sources: self
                    .source_map()
                    .entries()
                    .iter()
                    .map(|entry| (entry.source_id, entry.relative_path.clone()))
                    .collect(),
                bindings: self.binding_names(),
            };
            let (report, functions) =
                runmat_mir::analysis::selected_body_reachability(self.mir(), &names, &roots);
            if !included.iter().all(|function| functions.contains(function)) {
                return Err("function-only root is absent from selected MIR reachability".into());
            }
            Some((report, functions))
        };
        let mut selected_local_functions = selected_scope
            .as_ref()
            .map(|(_, functions)| functions.clone())
            .unwrap_or_default();
        let script_owners = if include_script {
            self.compiled_script_owner_ids()?
        } else {
            std::collections::BTreeSet::new()
        };
        if include_script {
            for function in &script_owners {
                selected_local_functions.insert(*function);
            }
            if let Some(included) = included {
                for function in included {
                    selected_local_functions.insert(*function);
                }
            }
        }
        let selected_report = if selected_scope.is_none() && included.is_some() {
            let roots = selected_local_functions.iter().copied().collect();
            let names = runmat_mir::analysis::ReachabilityNames {
                sources: self
                    .source_map()
                    .entries()
                    .iter()
                    .map(|entry| (entry.source_id, entry.relative_path.clone()))
                    .collect(),
                bindings: self.binding_names(),
            };
            Some(runmat_mir::analysis::selected_body_reachability(
                self.mir(),
                &names,
                &roots,
            ))
        } else {
            None
        };
        let selected_functions = selected_local_functions
            .into_iter()
            .filter(|function| script_owners.contains(function) || self.owns_callable(*function))
            .map(|function| self.portable_function_for_local(function))
            .collect::<Result<std::collections::BTreeSet<_>, _>>()?;
        let inferred = match (&selected_scope, &selected_report) {
            (Some((report, functions)), _) | (_, Some((report, functions))) => {
                Self::inferred_interop_manifest_for_report(
                    report,
                    self.bytecode(),
                    functions,
                    include_script,
                )
            }
            _ => self.inferred_interop_manifest(),
        };
        let interop = runmat_types::InteropManifest::merge([inferred, interop])
            .map_err(|error| format!("{}: {}", error.path, error.message))?;
        let wire = self.component_instruction_revision();
        let payloads = self.component_payloads(included, include_script, wire)?;
        let revisions = self.component_revisions(wire)?;
        let components = component_descriptors(&payloads, &revisions)?;
        // Only the exact native projection can supply the digest inputs.
        // Keep the small descriptors, never the serialized program or grants.
        #[cfg(not(target_arch = "wasm32"))]
        if include_script && included == self.portable_selection().map(|(current, _)| current) {
            self.native_components.get_or_init(|| components.clone());
        }
        let entrypoint = resolve(self)?;
        let (
            entrypoint_name,
            entrypoint_compiled,
            entrypoint_function,
            entrypoint_kind,
            declaration_class,
        ) = match entrypoint {
            super::portable_entrypoint::PortableEntrypoint::Callable {
                name,
                compiled_function,
                function,
                kind,
                ..
            } => (name, Some(compiled_function), Some(function), kind, None),
            super::portable_entrypoint::PortableEntrypoint::DeclarationOnly(class) => (
                class.display_name().to_string(),
                None,
                None,
                runmat_execution::ExecutableEntrypointKind::DeclarationOnly,
                Some(class),
            ),
        };
        if automatic_selection.is_some()
            && entrypoint_compiled.is_some_and(|function| {
                !script_owners.contains(&function)
                    && included.is_none_or(|selected| !selected.contains(&function))
            })
        {
            return Err("preferred entrypoint belongs to a retained definition product".into());
        }
        // Cold products retain their original interoperability contract. Select
        // it before deriving capabilities so adapter requirements participate
        // in the same canonical reconstruction as fresh products. Do not copy
        // capability claims from the incoming manifest.
        let interop = self
            .imported_contract
            .as_deref()
            .map_or(interop, |imported| imported.interop.clone());
        let mut capabilities = runmat_types::CapabilitySet(
            self.analysis()
                .functions
                .iter()
                .filter(|function| {
                    included.is_none() || selected_functions.contains(&function.function)
                })
                .flat_map(|function| function.capabilities.0.iter().copied())
                .collect(),
        );
        for adapter in &interop.adapters {
            capabilities
                .0
                .extend(adapter.capabilities.0.iter().copied());
        }
        if !interop.foreign_types.is_empty() || !interop.adapters.is_empty() {
            capabilities
                .0
                .insert(runmat_types::CapabilityRequirement::ForeignRuntime);
        }
        let selected_functions = included.map(|_| &selected_functions);
        let mut parallel = self.analysis().parallel.clone();
        if let Some(functions) = selected_functions {
            parallel
                .parfor_regions
                .retain(|region| functions.contains(&region.id.0.function));
            parallel
                .spmd_regions
                .retain(|region| functions.contains(&region.id.0.function));
            parallel
                .distributed_values
                .retain(|value| functions.contains(&value.id.function));
            parallel
                .collectives
                .retain(|collective| functions.contains(&collective.id.region.0.function));
        }
        parallel::validate(self, &parallel, selected_functions)?;
        let mut optional_sections = Vec::new();
        if let Some((_, imports)) = automatic_selection {
            if !imports.is_empty() {
                optional_sections.push(
                    runmat_execution::executable::static_import_section(imports.to_vec())
                        .map_err(|error| error.to_string())?,
                );
            }
        }
        // A restored product also keeps its original parallel and
        // optional-section contracts rather than re-deriving them.
        let (parallel, mut optional_sections) = match self.imported_contract.as_deref() {
            Some(imported) => (
                imported.parallel.clone(),
                imported
                    .optional_sections
                    .iter()
                    .filter(|section| {
                        section.name != runmat_execution::executable::STATIC_IMPORT_SECTION
                    })
                    .cloned()
                    .chain(optional_sections)
                    .collect(),
            ),
            None => (parallel, optional_sections),
        };
        optional_sections.sort_by(|left, right| left.name.cmp(&right.name));
        let manifest = runmat_execution::ExecutableUnitManifest {
            dependencies: Vec::new(),
            schema_version: runmat_execution::EXECUTABLE_UNIT_SCHEMA_VERSION,
            identity: runmat_execution::ExecutableIdentity {
                program: self.revision().program_revision.clone(),
                root_package: self.source().owner_identity.clone(),
                entrypoint: entrypoint_name,
                entrypoint_function,
                entrypoint_kind,
                declaration_class,
                source_digest: self
                    .revision()
                    .source_digest
                    .parse()
                    .map_err(|error: runmat_execution::ContractError| error.to_string())?,
            },
            revisions,
            components,
            capabilities,
            regions: self
                .analysis()
                .regions
                .iter()
                .filter(|region| {
                    selected_functions
                        .is_none_or(|functions| functions.contains(&region.contract.id.function))
                })
                .map(|region| region.contract.clone())
                .collect(),
            interop,
            parallel,
            optional_sections,
        };
        runmat_execution::ExecutableUnitEnvelope::new(manifest, payloads)
            .map_err(|error| error.to_string())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn native_product_digest(&self) -> Result<runmat_execution::Digest, String> {
        let wire = self.component_instruction_revision();
        let revisions = self.component_revisions(wire)?;
        let selection = self.portable_selection();
        let encoded;
        let components = if let Some(components) = self.native_components.get() {
            components
        } else {
            encoded = component_descriptors(
                &self.component_payloads(selection.map(|(current, _)| current), true, wire)?,
                &revisions,
            )?;
            &encoded
        };
        // VM layout, registry and bytecode also own the retained interpreter
        // capture, resume locations and coverage instrumentation.
        Ok(runmat_execution::Digest::sha256(canonical_json(&(
            "runmat-native-compilation-v1",
            revisions,
            components,
            selection.map(|(_, imports)| imports),
            self.binding_names(),
            self.inferred_interop_manifest(),
            &self.source().owner_identity,
            &self.source().relative_path,
        ))?))
    }

    /// Adapter families proven reachable from this immutable compiled unit.
    /// Artifact identities are attached by a frozen project issuer separately.
    pub fn inferred_interop_manifest(&self) -> runmat_types::InteropManifest {
        let (report, functions) = self.reachability_analysis();
        Self::inferred_interop_manifest_for_report(&report, self.bytecode(), &functions, true)
    }

    pub(crate) fn inferred_interop_manifest_for_report(
        report: &runmat_mir::analysis::ReachabilityReport,
        code: &runmat_vm::Bytecode,
        functions: &std::collections::BTreeSet<runmat_hir::FunctionId>,
        include_script: bool,
    ) -> runmat_types::InteropManifest {
        let mut families = std::collections::BTreeSet::new();
        for builtin in report.nodes.iter().filter_map(|node| node.builtin_id()) {
            if let Some(entry) = runmat_builtins::builtin_catalog_entry_by_name(&builtin.0) {
                if let runmat_builtins::BuiltinLinkPolicy::ForeignRuntime(family) =
                    entry.link.policy
                {
                    families.insert(family);
                }
            }
        }
        // A constructor or static method may need the Java loader before
        // its owner can be resolved. Inspect only imports in retained bodies.
        let mut wildcard = false;
        let mut imported = std::collections::BTreeSet::new();
        let mut collect_imports = |body: &[runmat_vm::Instr]| {
            for op in body {
                if let runmat_vm::Instr::RegisterImport {
                    path,
                    wildcard: all,
                } = op
                {
                    if *all {
                        wildcard = true;
                    } else if let Some(class) = path.last() {
                        imported.insert(class.clone());
                    }
                }
            }
        };
        if include_script {
            collect_imports(&code.instructions);
        }
        for id in functions {
            if let Some(f) = code
                .bound_functions
                .get(id)
                .or_else(|| code.function_registry.get(*id))
            {
                collect_imports(&f.instructions);
            }
        }
        // A qualified constructor or static method may be the only
        // reference to Java. Bound project functions keep their own owner.
        if report.nodes.iter().any(|node| {
            use runmat_mir::analysis::ReachabilityNodeKind;
            matches!(
                node.kind,
                ReachabilityNodeKind::RuntimeCatalog | ReachabilityNodeKind::ExternalCallable
            ) && (node.symbol.starts_with("java.")
                || node.symbol.starts_with("javax.")
                || (node.symbol.matches('.').count() <= 1
                    && (imported.contains(node.symbol.split('.').next().unwrap_or_default())
                        || (wildcard
                            && node.symbol.chars().next().is_some_and(char::is_uppercase)))))
        }) {
            families.insert(runmat_builtins::ForeignAdapterFamily::Java);
        }
        let python = super::reachability_requires_python(report)
            || families.contains(&runmat_builtins::ForeignAdapterFamily::Python);
        if python {
            families.insert(runmat_builtins::ForeignAdapterFamily::Python);
        }
        if families.is_empty() {
            return runmat_types::InteropManifest::empty();
        }
        let mut adapters = families
            .into_iter()
            .map(|family| runmat_types::ForeignAdapterRequirement {
                adapter: runmat_types::ForeignAdapterId::new(family.adapter_id())
                    .expect("canonical builtin foreign adapter identity"),
                minimum_version: 1,
                capabilities: runmat_types::CapabilitySet(std::collections::BTreeSet::from([
                    runmat_types::CapabilityRequirement::ForeignRuntime,
                ])),
                execution_stack: runmat_types::ExecutionStackRequirement::Process,
                artifact_identities: Vec::new(),
            })
            .collect::<Vec<_>>();
        adapters.sort_by(|left, right| left.adapter.cmp(&right.adapter));
        runmat_types::InteropManifest {
            schema_version: runmat_types::INTEROP_MANIFEST_SCHEMA_VERSION,
            foreign_types: python
                .then(super::python_environment_requirement)
                .into_iter()
                .collect(),
            adapters,
            adapter_contracts: Vec::new(),
        }
    }

    /// Imported products keep their admitted wire. Fresh compiler output
    /// selects the ordered-input pair whenever a body carries `~` positions.
    fn component_instruction_revision(&self) -> runmat_vm::InstructionWireRevision {
        self.imported_contract.as_ref().map_or_else(
            || self.compiled_instruction_revision(),
            |contract| contract.instruction_revision,
        )
    }

    fn component_revisions(
        &self,
        instruction_revision: runmat_vm::InstructionWireRevision,
    ) -> Result<runmat_execution::ExecutableComponentRevisions, String> {
        let analysis = &self.analysis().revision;
        let (mir_schema, vm_layout_schema) = instruction_revision.executable_layout_schemas();
        if self.imported_contract.is_none()
            && instruction_revision < runmat_vm::InstructionWireRevision::OrderedInputs
            && (mir_schema, vm_layout_schema)
                != (
                    runmat_mir::MIR_SCHEMA_VERSION,
                    runmat_vm::VM_LAYOUT_SCHEMA_VERSION,
                )
        {
            return Err("the compiler cannot emit this executable component revision tuple".into());
        }
        Ok(runmat_execution::ExecutableComponentRevisions {
            catalog_schema: u16::try_from(analysis.catalog_schema)
                .map_err(|_| "builtin catalog schema exceeds the executable schema".to_string())?,
            catalog_fingerprint: runmat_execution::Digest::from_bytes(analysis.catalog_fingerprint),
            contract_schema: runmat_types::RUNMAT_TYPES_SCHEMA.major,
            contract_fingerprint: runmat_execution::Digest::sha256(format!(
                "runmat-types-contract-v{}.{}",
                runmat_types::RUNMAT_TYPES_SCHEMA.major,
                runmat_types::RUNMAT_TYPES_SCHEMA.minor
            )),
            analysis_schema: analysis.schema_version,
            mir_schema,
            bytecode_schema: instruction_revision.bytecode_schema(),
            vm_layout_schema,
            function_registry_schema: instruction_revision.function_registry_schema(),
            source_map_schema: SOURCE_MAP_SCHEMA_VERSION,
            region_schema: runmat_types::REGION_CONTRACT_SCHEMA_VERSION,
            interop_schema: runmat_types::INTEROP_MANIFEST_SCHEMA_VERSION,
            parallel_schema: runmat_types::PARALLEL_MANIFEST_SCHEMA_VERSION,
        })
    }

    fn component_payloads(
        &self,
        included: Option<&std::collections::HashSet<runmat_hir::FunctionId>>,
        include_script: bool,
        instruction_revision: runmat_vm::InstructionWireRevision,
    ) -> Result<Vec<runmat_execution::ExecutableComponentPayload>, String> {
        use runmat_execution::{ExecutableComponentKind as Kind, ExecutableComponentPayload};

        let ordered = instruction_revision >= runmat_vm::InstructionWireRevision::OrderedInputs;
        if ordered {
            self.mir().verify_retained_ordered_function_inputs()?;
        } else {
            self.mir().verify_legacy_function_inputs()?;
        }
        self.source_map().validate_content_revisions()?;

        let source_map = PortableSourceMap {
            entries: self
                .source_map()
                .entries()
                .iter()
                .map(|entry| PortableSourceEntry {
                    source_id: entry.source_id,
                    owner_identity: &entry.owner_identity,
                    relative_path: &entry.relative_path,
                    content_revision: &entry.content_revision,
                    display_name: &entry.display_name,
                    text: &entry.text,
                })
                .collect(),
        };
        let (bytecode, functions) = self.project_component_code(included, include_script)?;
        if ordered {
            self.check_ordered_component_registry(&functions)?;
        }
        instruction_revision.validate_bytecode(&bytecode)?;
        instruction_revision.validate_registry(&functions)?;
        // Validate each component before serializing the next one. Report only
        // the component and size, since the payload can contain source text.
        let payload = |kind: Kind, bytes: Vec<u8>| {
            let size = bytes.len();
            ExecutableComponentPayload::new(kind, bytes)
                .map_err(|error| format!("{kind:?} ({size} bytes): {error}"))
        };
        Ok(vec![
            payload(Kind::Mir, canonical_json(self.mir())?)?,
            payload(Kind::Analysis, self.analysis().canonical_bytes()?)?,
            payload(Kind::Bytecode, canonical_json(&bytecode)?)?,
            payload(Kind::VmLayout, canonical_json(self.vm_layout())?)?,
            payload(Kind::FunctionRegistry, canonical_json(&functions)?)?,
            payload(Kind::SourceMap, canonical_json(&source_map)?)?,
        ])
    }

    fn check_ordered_component_registry(
        &self,
        functions: &runmat_vm::FunctionRegistry,
    ) -> Result<(), String> {
        use runmat_execution::FunctionBindingOrigin;
        use runmat_types::FunctionInputTarget;

        for (&function, body) in &functions.functions {
            let origin = FunctionBindingOrigin::from_revision(
                &self.revision().program_revision,
                body.portable_function,
            )
            .map_err(|error| error.to_string())?;
            if body.function != function
                || body.binding_origin != Some(origin)
                || !self.owns_callable(function)
            {
                return Err(
                    "ordered encoder registry contains a body outside the selected product".into(),
                );
            }
            let mir = self.mir().retained_ordered_function_inputs(function)?;
            let (checked, mir) = match (&body.ordered_inputs, mir) {
                (Some(checked), Some(mir)) => (checked.targets(), mir),
                (None, None) => continue,
                _ => return Err("ordered encoder registry differs from its retained MIR".into()),
            };
            let layout = self
                .vm_layout()
                .functions
                .get(&function)
                .ok_or("ordered encoder body lost its selected VM layout")?;
            let selected = mir.targets();
            let resolve = |local| {
                layout
                    .mir_local_slots
                    .get(&local)
                    .copied()
                    .ok_or("ordered encoder input has no selected VM slot")
            };
            if checked.fixed().len() != selected.fixed().len()
                || checked.minimum_fixed() != selected.minimum_fixed()
                || checked.varargin() != selected.varargin().map(resolve).transpose()?
            {
                return Err("ordered encoder body differs from its selected declaration".into());
            }
            for (&expected, &actual) in selected.fixed().iter().zip(checked.fixed()) {
                let expected = match expected {
                    FunctionInputTarget::Bind(local) => FunctionInputTarget::Bind(resolve(local)?),
                    FunctionInputTarget::Ignore => FunctionInputTarget::Ignore,
                };
                if actual != expected {
                    return Err("ordered encoder body differs from its selected input slots".into());
                }
            }
        }
        Ok(())
    }

    fn project_component_code(
        &self,
        included: Option<&std::collections::HashSet<runmat_hir::FunctionId>>,
        include_script: bool,
    ) -> Result<(runmat_vm::Bytecode, runmat_vm::FunctionRegistry), String> {
        let mut bytecode = if include_script {
            self.bytecode().clone()
        } else {
            runmat_vm::Bytecode::with_instructions(Vec::new(), 0)
        };
        bytecode.bound_functions.clear();
        bytecode.function_registry = runmat_vm::FunctionRegistry::default();
        bytecode.layout = None;
        bytecode.validate_portable_source_origins()?;
        let mut functions = self.functions().clone();
        if let Some(included) = included {
            let omitted = functions
                .functions
                .keys()
                .filter(|function| !included.contains(function))
                .copied()
                .collect::<Vec<_>>();
            for function in omitted {
                functions.remove(function);
            }
        }
        functions.validate_portable_source_origins()?;
        // Complete envelopes keep inherited projections for Core. Binding
        // their original dependencies already compared those exact bodies
        // against their immutable owners. Each original product validates its
        // own partition when it is encoded; a projection's rebased ordinal
        // does not move that partition into this product's source map.
        self.source_map().validate_private_source_owners(
            functions
                .functions
                .iter()
                .filter(|(id, _)| !self.original_dependencies().contains_key(id)),
        )?;
        for function in functions.functions.values_mut() {
            if function.binding_origin.is_none() {
                function.binding_origin = Some(
                    runmat_execution::FunctionBindingOrigin::from_revision(
                        &self.revision().program_revision,
                        function.portable_function,
                    )
                    .map_err(|error| error.to_string())?,
                );
            }
            function.source_file = function
                .source_id
                .and_then(runmat_vm::BytecodeSourceRef::program)
                .and_then(|ordinal| {
                    self.source_map()
                        .entries()
                        .get(usize::try_from(ordinal.0).ok()?)
                })
                .map(|entry| entry.relative_path.clone());
        }
        Ok((bytecode, functions))
    }

    fn compiled_instruction_revision(&self) -> runmat_vm::InstructionWireRevision {
        runmat_vm::InstructionWireRevision::for_compiled_instructions(
            self.bytecode().instructions.iter().chain(
                self.functions()
                    .functions
                    .values()
                    .flat_map(|function| &function.instructions),
            ),
        )
        .with_ordered_inputs(
            self.mir()
                .bodies
                .values()
                .any(|body| body.abi.ordered_inputs.is_some()),
        )
    }
}

fn with_static_imports(
    mut envelope: runmat_execution::ExecutableUnitEnvelope,
    imports: Vec<runmat_execution::executable::ExecutableStaticImport>,
) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
    if !imports.is_empty() {
        envelope.manifest.optional_sections.push(
            runmat_execution::executable::static_import_section(imports)
                .map_err(|error| error.to_string())?,
        );
        envelope
            .manifest
            .optional_sections
            .sort_by(|left, right| left.name.cmp(&right.name));
    }
    Ok(envelope)
}

pub(super) fn canonical_json(value: &impl Serialize) -> Result<Vec<u8>, String> {
    let value = serde_json::to_value(value).map_err(|error| error.to_string())?;
    serde_json::to_vec(&value).map_err(|error| error.to_string())
}

fn component_descriptors(
    payloads: &[runmat_execution::ExecutableComponentPayload],
    revisions: &runmat_execution::ExecutableComponentRevisions,
) -> Result<Vec<runmat_execution::ExecutableComponentDescriptor>, String> {
    payloads
        .iter()
        .map(|payload| {
            runmat_execution::ExecutableComponentDescriptor::from_payload(
                payload.kind,
                payload.kind.schema_version(revisions),
                &payload.bytes,
            )
            .map_err(|error| error.to_string())
        })
        .collect()
}

trait ComponentSchema {
    fn schema_version(self, revisions: &runmat_execution::ExecutableComponentRevisions) -> u16;
}

impl ComponentSchema for runmat_execution::ExecutableComponentKind {
    fn schema_version(self, revisions: &runmat_execution::ExecutableComponentRevisions) -> u16 {
        match self {
            Self::Mir => revisions.mir_schema,
            Self::Analysis => revisions.analysis_schema,
            Self::Bytecode => revisions.bytecode_schema,
            Self::VmLayout => revisions.vm_layout_schema,
            Self::FunctionRegistry => revisions.function_registry_schema,
            Self::SourceMap => revisions.source_map_schema,
        }
    }
}
