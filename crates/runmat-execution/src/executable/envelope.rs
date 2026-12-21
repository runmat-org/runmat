use serde::{Deserialize, Serialize};

use super::{ExecutableComponentKind, ExecutableComponentPayload, ExecutableUnitManifest};
use crate::{ContractError, Digest};

pub const EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES: usize = 256 * 1024 * 1024;
/// Longest text one admitted executable unit occupies in a human-readable contract: its
/// canonical base64 spelling (see [`crate::wire_bytes`]). Contracts that carry program artifacts
/// or retained units bound their decoded strings by this, not by an identifier-sized limit.
pub const EXECUTABLE_UNIT_ENVELOPE_MAX_WIRE_TEXT_BYTES: usize =
    crate::wire_bytes::text_len(EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES);

/// Revision fields admitted before any executable component is decoded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutableUnitAdmission {
    pub schema_version: u16,
    pub identity: super::ExecutableIdentity,
    pub revisions: super::ExecutableComponentRevisions,
    pub capabilities: runmat_types::CapabilitySet,
    pub interop: runmat_types::InteropManifest,
}

#[derive(Deserialize)]
struct AdmissionEnvelope {
    schema_version: u16,
    manifest: AdmissionManifest,
}

#[derive(Deserialize)]
struct AdmissionManifest {
    identity: super::ExecutableIdentity,
    revisions: super::ExecutableComponentRevisions,
    capabilities: runmat_types::CapabilitySet,
    interop: runmat_types::InteropManifest,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutableUnitEnvelope {
    pub schema_version: u16,
    pub manifest: ExecutableUnitManifest,
    pub payloads: Vec<ExecutableComponentPayload>,
    pub dependency_products: Vec<super::ExecutableDependencyProduct>,
}

impl ExecutableUnitEnvelope {
    /// Read only the bounded transport envelope's revision header. Component
    /// payloads remain opaque and are not decoded into MIR, analysis, or
    /// bytecode types until the caller admits these revisions.
    pub fn admission(bytes: &[u8]) -> Result<ExecutableUnitAdmission, ContractError> {
        if bytes.len() > EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES {
            return Err(ContractError::Limit {
                field: "executable.envelope",
                limit: EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES as u64,
            });
        }
        let header = serde_json::from_slice::<AdmissionEnvelope>(bytes)
            .map_err(|error| ContractError::invalid("executable.envelope", error.to_string()))?;
        if header.schema_version != super::EXECUTABLE_UNIT_SCHEMA_VERSION {
            return Err(ContractError::UnsupportedSchema {
                actual: header.schema_version,
                supported: super::EXECUTABLE_UNIT_SCHEMA_VERSION,
            });
        }
        Ok(ExecutableUnitAdmission {
            schema_version: header.schema_version,
            identity: header.manifest.identity,
            revisions: header.manifest.revisions,
            capabilities: header.manifest.capabilities,
            interop: header.manifest.interop,
        })
    }

    pub fn new(
        manifest: ExecutableUnitManifest,
        payloads: Vec<ExecutableComponentPayload>,
    ) -> Result<Self, ContractError> {
        Self::with_dependencies(manifest, payloads, Vec::new())
    }

    pub fn with_dependencies(
        mut manifest: ExecutableUnitManifest,
        payloads: Vec<ExecutableComponentPayload>,
        dependency_products: Vec<super::ExecutableDependencyProduct>,
    ) -> Result<Self, ContractError> {
        if dependency_products.len() > super::EXECUTABLE_DEPENDENCY_MAX_PRODUCTS {
            return Err(ContractError::Limit {
                field: "executable.dependencies",
                limit: super::EXECUTABLE_DEPENDENCY_MAX_PRODUCTS as u64,
            });
        }
        manifest.dependencies = dependency_products
            .iter()
            .map(|product| product.descriptor())
            .collect::<Result<Vec<_>, _>>()?;
        let envelope = Self {
            schema_version: super::EXECUTABLE_UNIT_SCHEMA_VERSION,
            manifest,
            payloads,
            dependency_products,
        };
        envelope.validate()?;
        Ok(envelope)
    }

    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema_version != super::EXECUTABLE_UNIT_SCHEMA_VERSION {
            return Err(ContractError::UnsupportedSchema {
                actual: self.schema_version,
                supported: super::EXECUTABLE_UNIT_SCHEMA_VERSION,
            });
        }
        self.manifest.validate()?;
        super::dependencies::validate_products(
            &self.manifest.dependencies,
            &self.dependency_products,
        )?;
        validate_payloads(&self.manifest, &self.payloads)?;
        if self.manifest.revisions.source_map_schema == 2 {
            let source_map = self
                .component(ExecutableComponentKind::SourceMap)
                .ok_or_else(|| {
                    ContractError::invalid("executable.source_map", "source map is missing")
                })?;
            super::ExecutableSourceMapV2::decode(&source_map.bytes)?;
        }
        Ok(())
    }

    pub fn canonical_bytes(&self) -> Result<Vec<u8>, ContractError> {
        self.validate()?;
        let bytes = serde_json::to_vec(self)
            .map_err(|error| ContractError::invalid("executable.envelope", error.to_string()))?;
        if bytes.len() > EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES {
            return Err(ContractError::Limit {
                field: "executable.envelope",
                limit: EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES as u64,
            });
        }
        Ok(bytes)
    }

    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, ContractError> {
        if bytes.len() > EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES {
            return Err(ContractError::Limit {
                field: "executable.envelope",
                limit: EXECUTABLE_UNIT_ENVELOPE_MAX_BYTES as u64,
            });
        }
        let envelope = serde_json::from_slice::<Self>(bytes)
            .map_err(|error| ContractError::invalid("executable.envelope", error.to_string()))?;
        // canonical_bytes validates the decoded envelope before encoding it.
        if envelope.canonical_bytes()? != bytes {
            return Err(ContractError::invalid(
                "executable.envelope",
                "encoding is valid JSON but not canonical RunMat JSON",
            ));
        }
        Ok(envelope)
    }

    pub fn cache_key(&self) -> Result<Digest, ContractError> {
        self.canonical_bytes().map(Digest::sha256)
    }

    pub fn component(&self, kind: ExecutableComponentKind) -> Option<&ExecutableComponentPayload> {
        self.payloads.iter().find(|payload| payload.kind == kind)
    }
}

pub(super) fn validate_payloads(
    manifest: &ExecutableUnitManifest,
    payloads: &[ExecutableComponentPayload],
) -> Result<(), ContractError> {
    if payloads.len() != manifest.components.len() {
        return Err(ContractError::invalid(
            "executable.payloads",
            "payload count does not match the component manifest",
        ));
    }
    for (payload, descriptor) in payloads.iter().zip(&manifest.components) {
        if payload.kind != descriptor.kind
            || payload.bytes.len() as u64 != descriptor.encoded_length
            || Digest::sha256(&payload.bytes) != descriptor.digest
        {
            return Err(ContractError::invalid(
                "executable.payloads",
                "payload identity does not match the component manifest",
            ));
        }
    }
    Ok(())
}
