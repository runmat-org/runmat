use std::collections::BTreeSet;

use runmat_types::{
    CapabilitySet, ExecutionStackRequirement, ForeignAdapterId, ForeignCapability, InteropManifest,
    WasmInteropPolicy,
};
use serde::{Deserialize, Serialize};

use super::NativeTargetIdentity;
use crate::security::ExecutionTrustTier;
use crate::{ContractError, Digest, LanguageCompatibilityMode, ProgramEnvironment};

pub const EXECUTION_HOST_SCHEMA_VERSION: u16 = 1;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForeignAdapterInventory {
    pub adapter: ForeignAdapterId,
    pub version: u32,
    pub capabilities: CapabilitySet,
    pub foreign_capabilities: BTreeSet<ForeignCapability>,
    pub execution_stack: ExecutionStackRequirement,
    pub supports_wasm: bool,
    pub supports_host_bridge: bool,
}

impl ForeignAdapterInventory {
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.version == 0 {
            return Err(ContractError::invalid(
                "foreign adapter inventory",
                "version must be non-zero",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "target")]
pub enum ExecutionHostTarget {
    Native(NativeTargetIdentity),
    BrowserWasm,
}

/// The RunMat that packed a program or that a host runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RunMatBuild {
    pub semantic_schema: u32,
    pub compiler_schema: u32,
    pub runtime_fingerprint: Digest,
    pub catalog_fingerprint: Digest,
}

impl RunMatBuild {
    /// Whether a host with this build may execute a program that `sender` packed.
    pub fn may_execute(&self, sender: &Self) -> bool {
        self.semantic_schema == sender.semantic_schema
            && self.compiler_schema == sender.compiler_schema
            && self.runtime_fingerprint == sender.runtime_fingerprint
            && self.has_functions_of(sender)
    }

    /// Whether this build has the builtin functions that a program of `sender` relies on.
    /// Placement asks only here.
    pub fn has_functions_of(&self, sender: &Self) -> bool {
        self.catalog_fingerprint == sender.catalog_fingerprint
    }
}

impl From<&ProgramEnvironment> for RunMatBuild {
    fn from(environment: &ProgramEnvironment) -> Self {
        Self {
            semantic_schema: environment.semantic_schema,
            compiler_schema: environment.compiler_schema,
            runtime_fingerprint: environment.runtime_fingerprint,
            catalog_fingerprint: environment.catalog_fingerprint,
        }
    }
}

impl From<&ExecutionHostInventory> for RunMatBuild {
    fn from(host: &ExecutionHostInventory) -> Self {
        Self {
            semantic_schema: host.semantic_schema,
            compiler_schema: host.compiler_schema,
            runtime_fingerprint: host.runtime_fingerprint,
            catalog_fingerprint: host.catalog_fingerprint,
        }
    }
}

/// Placement facts from one additional, independently admitted executable
/// unit. This never merges foreign names or changes the primary recipe.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedUnitHostRequirement {
    pub environment: ProgramEnvironment,
    pub interop: InteropManifest,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionHostRequirement {
    pub schema_version: u16,
    pub environment: ProgramEnvironment,
    pub native_target: Option<NativeTargetIdentity>,
    pub capabilities: CapabilitySet,
    pub interop: InteropManifest,
    /// Placement facts for additional selected executable units. The primary
    /// environment and interop remain the build recipe's identity; each
    /// retained unit is checked independently without merging foreign names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub additional_units: Vec<SelectedUnitHostRequirement>,
    pub execution_stack: ExecutionStackRequirement,
    pub permitted_trust_tiers: BTreeSet<ExecutionTrustTier>,
}

impl ExecutionHostRequirement {
    pub fn portable(
        environment: ProgramEnvironment,
        capabilities: CapabilitySet,
        interop: InteropManifest,
        permitted_trust_tiers: BTreeSet<ExecutionTrustTier>,
    ) -> Result<Self, ContractError> {
        let execution_stack = interop
            .adapters
            .iter()
            .map(|adapter| adapter.execution_stack)
            .max()
            .unwrap_or_default();
        let requirement = Self {
            schema_version: EXECUTION_HOST_SCHEMA_VERSION,
            environment,
            native_target: None,
            capabilities,
            interop,
            additional_units: Vec::new(),
            execution_stack,
            permitted_trust_tiers,
        };
        requirement.validate()?;
        Ok(requirement)
    }

    pub fn with_selected_unit_requirements(
        mut self,
        additional: Vec<SelectedUnitHostRequirement>,
    ) -> Result<Self, ContractError> {
        self.additional_units = additional;
        let selected_stack = self
            .interop_manifests()
            .flat_map(|manifest| manifest.adapters.iter())
            .map(|adapter| adapter.execution_stack)
            .max()
            .unwrap_or_default();
        self.execution_stack = self.execution_stack.max(selected_stack);
        self.validate()?;
        Ok(self)
    }

    fn interop_manifests(&self) -> impl Iterator<Item = &InteropManifest> {
        std::iter::once(&self.interop).chain(self.additional_units.iter().map(|unit| &unit.interop))
    }

    /// The environments of the program and of every other unit selected with it.
    pub fn environments(&self) -> impl Iterator<Item = &ProgramEnvironment> {
        std::iter::once(&self.environment)
            .chain(self.additional_units.iter().map(|unit| &unit.environment))
    }

    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema_version != EXECUTION_HOST_SCHEMA_VERSION {
            return Err(ContractError::UnsupportedSchema {
                actual: self.schema_version,
                supported: EXECUTION_HOST_SCHEMA_VERSION,
            });
        }
        for environment in self.environments() {
            environment.validate()?;
        }
        if let Some(target) = &self.native_target {
            target.validate()?;
        }
        for manifest in self.interop_manifests() {
            manifest
                .validate()
                .map_err(|error| ContractError::invalid("interop manifest", error.to_string()))?;
        }
        if self.additional_units.len() >= crate::value::GRAPH_MAX_SELECTED_UNITS {
            return Err(ContractError::invalid(
                "selected unit placement",
                "additional unit count exceeds selected graph-unit bound",
            ));
        }
        let additional_bytes = self
            .additional_units
            .iter()
            .try_fold(0usize, |total, unit| {
                let bytes = serde_json::to_vec(unit).map_err(|error| {
                    ContractError::invalid("selected unit placement", error.to_string())
                })?;
                total.checked_add(bytes.len()).ok_or_else(|| {
                    ContractError::invalid("selected unit placement", "serialized size overflows")
                })
            })?;
        if additional_bytes > crate::EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES {
            return Err(ContractError::invalid(
                "selected unit placement",
                "additional unit facts exceed selected executable bytes bound",
            ));
        }
        let adapter_stack = self
            .interop_manifests()
            .flat_map(|manifest| manifest.adapters.iter())
            .map(|adapter| adapter.execution_stack)
            .max()
            .unwrap_or_default();
        if self.execution_stack < adapter_stack {
            return Err(ContractError::invalid(
                "execution host requirement",
                "aggregate execution stack is weaker than an adapter requirement",
            ));
        }
        if self.permitted_trust_tiers.is_empty() {
            return Err(ContractError::invalid(
                "execution host trust policy",
                "at least one trust tier must be permitted",
            ));
        }
        Ok(())
    }

    pub fn is_satisfied_by(&self, host: &ExecutionHostInventory) -> Result<(), ContractError> {
        self.validate()?;
        host.validate()?;
        let host_build = RunMatBuild::from(host);
        if let Some(environment) = self.environments().find(|environment| {
            !(host_build.may_execute(&RunMatBuild::from(*environment))
                && host
                    .compatibility_modes
                    .contains(&environment.compatibility_mode))
        }) {
            let differing = [
                (environment.semantic_schema != host.semantic_schema).then_some("semantic schema"),
                (environment.compiler_schema != host.compiler_schema).then_some("compiler schema"),
                (environment.runtime_fingerprint != host.runtime_fingerprint)
                    .then_some("runtime fingerprint"),
                (!host_build.has_functions_of(&RunMatBuild::from(environment)))
                    .then_some("catalog fingerprint"),
                (!host
                    .compatibility_modes
                    .contains(&environment.compatibility_mode))
                .then_some("compatibility mode"),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(", ");
            return Err(ContractError::invalid(
                "execution host",
                format!(
                    "runtime, compiler, catalog, or compatibility-mode identity differs ({differing}): \
                     required schemas {}/{} runtime {} catalog {}, host schemas {}/{} runtime {} catalog {}",
                    environment.semantic_schema,
                    environment.compiler_schema,
                    environment.runtime_fingerprint,
                    environment.catalog_fingerprint,
                    host.semantic_schema,
                    host.compiler_schema,
                    host.runtime_fingerprint,
                    host.catalog_fingerprint,
                ),
            ));
        }
        match (&self.native_target, &host.target) {
            (None, _) => {}
            (Some(required), ExecutionHostTarget::Native(actual)) if required == actual => {}
            (Some(_), _) => {
                return Err(ContractError::invalid(
                    "execution host",
                    "native target identity differs",
                ));
            }
        }
        if !self.capabilities.0.is_subset(&host.capabilities.0)
            || !self.permitted_trust_tiers.contains(&host.trust_tier)
            || (self.execution_stack == ExecutionStackRequirement::Process
                && !host.process_stack_available)
        {
            return Err(ContractError::invalid(
                "execution host",
                "capability, trust, or execution-stack requirements are not satisfied",
            ));
        }
        for manifest in self.interop_manifests() {
            for requirement in &manifest.foreign_types {
                let adapter = host.adapter_for_family(&requirement.type_identity.family)?;
                if !requirement
                    .capabilities
                    .iter()
                    .all(|capability| adapter.foreign_capabilities.contains(capability))
                    || !host.supports_wasm_policy(requirement.wasm, adapter)
                {
                    return Err(ContractError::invalid(
                        "execution host",
                        "foreign type capability or WebAssembly policy is not satisfied",
                    ));
                }
            }
            for requirement in &manifest.adapters {
                let adapter = host.adapter(requirement.adapter.as_str())?;
                if adapter.version < requirement.minimum_version
                    || !requirement
                        .capabilities
                        .0
                        .is_subset(&adapter.capabilities.0)
                    || adapter.execution_stack < requirement.execution_stack
                {
                    return Err(ContractError::invalid(
                        "execution host",
                        "foreign adapter version, capability, or execution-stack requirements are not satisfied",
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use runmat_types::{
        CapabilitySet, ExecutionStackRequirement, ForeignAdapterId, ForeignAdapterRequirement,
        ForeignAffinity, ForeignLifetime, ForeignOwnership, ForeignRequirement,
        ForeignTypeIdentity, InteropManifest, INTEROP_MANIFEST_SCHEMA_VERSION,
    };

    use super::*;

    fn environment() -> ProgramEnvironment {
        ProgramEnvironment {
            semantic_schema: 1,
            compiler_schema: 1,
            runtime_fingerprint: crate::Digest::sha256(b"runtime"),
            catalog_fingerprint: crate::Digest::sha256(b"catalog"),
            compatibility_mode: LanguageCompatibilityMode::RunMat,
        }
    }

    fn adapter_requirement(stack: ExecutionStackRequirement) -> ForeignAdapterRequirement {
        ForeignAdapterRequirement {
            adapter: ForeignAdapterId::new("native").unwrap(),
            minimum_version: 1,
            capabilities: CapabilitySet::default(),
            execution_stack: stack,
            artifact_identities: Vec::new(),
        }
    }

    fn requirement(stack: ExecutionStackRequirement) -> ExecutionHostRequirement {
        ExecutionHostRequirement {
            schema_version: EXECUTION_HOST_SCHEMA_VERSION,
            environment: environment(),
            native_target: None,
            capabilities: CapabilitySet::default(),
            interop: InteropManifest {
                schema_version: INTEROP_MANIFEST_SCHEMA_VERSION,
                foreign_types: Vec::new(),
                adapters: vec![adapter_requirement(ExecutionStackRequirement::Process)],
                adapter_contracts: Vec::new(),
            },
            additional_units: Vec::new(),
            execution_stack: stack,
            permitted_trust_tiers: BTreeSet::from([ExecutionTrustTier::CustomerTrusted]),
        }
    }

    fn host(adapter_stack: ExecutionStackRequirement) -> ExecutionHostInventory {
        ExecutionHostInventory {
            schema_version: EXECUTION_HOST_SCHEMA_VERSION,
            semantic_schema: 1,
            compiler_schema: 1,
            runtime_fingerprint: crate::Digest::sha256(b"runtime"),
            catalog_fingerprint: crate::Digest::sha256(b"catalog"),
            compatibility_modes: BTreeSet::from([LanguageCompatibilityMode::RunMat]),
            target: ExecutionHostTarget::BrowserWasm,
            capabilities: CapabilitySet::default(),
            adapters: vec![ForeignAdapterInventory {
                adapter: ForeignAdapterId::new("native").unwrap(),
                version: 1,
                capabilities: CapabilitySet::default(),
                foreign_capabilities: BTreeSet::new(),
                execution_stack: adapter_stack,
                supports_wasm: true,
                supports_host_bridge: false,
            }],
            process_stack_available: true,
            host_bridge_available: false,
            trust_tier: ExecutionTrustTier::CustomerTrusted,
        }
    }

    #[test]
    fn aggregate_stack_cannot_weaken_an_adapter_requirement() {
        let error = requirement(ExecutionStackRequirement::Any)
            .validate()
            .unwrap_err();
        assert!(error.to_string().contains("aggregate execution stack"));
    }

    #[test]
    fn adapter_inventory_must_satisfy_its_declared_stack_contract() {
        let requirement = requirement(ExecutionStackRequirement::Process);
        let error = requirement
            .is_satisfied_by(&host(ExecutionStackRequirement::Any))
            .unwrap_err();
        assert!(error.to_string().contains("execution-stack"));
        requirement
            .is_satisfied_by(&host(ExecutionStackRequirement::Process))
            .unwrap();
    }

    #[test]
    fn selected_unit_placement_keeps_conflicting_logical_names_separate() {
        let mut primary = InteropManifest::empty();
        primary.foreign_types.push(ForeignRequirement {
            type_identity: ForeignTypeIdentity {
                family: "native".into(),
                name: "same_name".into(),
                version: 1,
            },
            ownership: ForeignOwnership::Owned,
            affinity: ForeignAffinity::AnyThread,
            lifetime: ForeignLifetime::Call,
            capabilities: Vec::new(),
            wasm: runmat_types::WasmInteropPolicy::Portable,
        });
        let mut retained = primary.clone();
        retained.foreign_types[0].ownership = ForeignOwnership::Borrowed;
        assert!(InteropManifest::merge([primary.clone(), retained.clone()]).is_err());

        let selected_requirement = ExecutionHostRequirement::portable(
            environment(),
            CapabilitySet::default(),
            primary,
            BTreeSet::from([ExecutionTrustTier::CustomerTrusted]),
        )
        .unwrap()
        .with_selected_unit_requirements(vec![SelectedUnitHostRequirement {
            environment: environment(),
            interop: retained,
        }])
        .unwrap();
        assert_eq!(selected_requirement.additional_units.len(), 1);
        selected_requirement
            .is_satisfied_by(&host(ExecutionStackRequirement::Process))
            .unwrap();
        let wire = serde_json::to_value(&selected_requirement).unwrap();
        assert_eq!(wire["additional_units"].as_array().unwrap().len(), 1);
        let mut stale = selected_requirement.clone();
        stale.additional_units[0].environment.catalog_fingerprint = crate::Digest::sha256(b"stale");
        assert!(stale
            .is_satisfied_by(&host(ExecutionStackRequirement::Process))
            .is_err());
        assert!(
            serde_json::to_value(requirement(ExecutionStackRequirement::Process))
                .unwrap()
                .get("additional_units")
                .is_none()
        );
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionHostInventory {
    pub schema_version: u16,
    pub semantic_schema: u32,
    pub compiler_schema: u32,
    pub runtime_fingerprint: crate::Digest,
    pub catalog_fingerprint: crate::Digest,
    pub compatibility_modes: BTreeSet<LanguageCompatibilityMode>,
    pub target: ExecutionHostTarget,
    pub capabilities: CapabilitySet,
    pub adapters: Vec<ForeignAdapterInventory>,
    pub process_stack_available: bool,
    pub host_bridge_available: bool,
    pub trust_tier: ExecutionTrustTier,
}

impl ExecutionHostInventory {
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema_version != EXECUTION_HOST_SCHEMA_VERSION {
            return Err(ContractError::UnsupportedSchema {
                actual: self.schema_version,
                supported: EXECUTION_HOST_SCHEMA_VERSION,
            });
        }
        if self.semantic_schema == 0
            || self.compiler_schema == 0
            || self.compatibility_modes.is_empty()
            || self
                .adapters
                .windows(2)
                .any(|pair| pair[0].adapter >= pair[1].adapter)
        {
            return Err(ContractError::invalid(
                "execution host inventory",
                "schemas, compatibility modes, and adapter ordering must be canonical",
            ));
        }
        if let ExecutionHostTarget::Native(target) = &self.target {
            target.validate()?;
        }
        for adapter in &self.adapters {
            adapter.validate()?;
        }
        Ok(())
    }

    fn adapter(&self, identity: &str) -> Result<&ForeignAdapterInventory, ContractError> {
        self.adapters
            .binary_search_by(|candidate| candidate.adapter.as_str().cmp(identity))
            .ok()
            .map(|index| &self.adapters[index])
            .ok_or_else(|| {
                ContractError::invalid("execution host", "required foreign adapter is unavailable")
            })
    }

    fn adapter_for_family(&self, family: &str) -> Result<&ForeignAdapterInventory, ContractError> {
        self.adapter(family)
    }

    fn supports_wasm_policy(
        &self,
        policy: WasmInteropPolicy,
        adapter: &ForeignAdapterInventory,
    ) -> bool {
        match (&self.target, policy) {
            (ExecutionHostTarget::Native(_), _) => true,
            (ExecutionHostTarget::BrowserWasm, WasmInteropPolicy::Portable) => {
                adapter.supports_wasm
            }
            (ExecutionHostTarget::BrowserWasm, WasmInteropPolicy::HostBridge) => {
                self.host_bridge_available && adapter.supports_host_bridge
            }
            (ExecutionHostTarget::BrowserWasm, WasmInteropPolicy::Reject) => false,
        }
    }
}
