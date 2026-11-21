use serde::{Deserialize, Serialize};

use super::algorithm;
use crate::descriptor::SourceDescriptor;

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FixtureId(String);

impl FixtureId {
    pub fn derive(suite_identity: &str, semantic_fixture_path: &str) -> Self {
        Self(algorithm::digest(
            "fixture",
            &[suite_identity, semantic_fixture_path],
        ))
    }

    /// Identify one attribute in the declaring source and its receiving
    /// suite. Equal expressions in two declarations are not the same request.
    pub fn derive_shared_declaration(
        suite_identity: &str,
        declaration: &SourceDescriptor,
        expression: &str,
    ) -> Self {
        Self(algorithm::digest(
            "shared-fixture-declaration",
            &[
                suite_identity,
                &declaration.owner_identity,
                &declaration.relative_path,
                &declaration.semantic_path,
                &declaration.span.start_byte.to_string(),
                &declaration.span.end_byte.to_string(),
                expression,
            ],
        ))
    }

    /// Identify one member of one materialization, without assuming that
    /// equal normalized metadata implies interchangeable live fixtures.
    pub fn derive_shared_member(
        declaration: &Self,
        ordinal: usize,
        normalized_identity: &str,
    ) -> Self {
        Self(algorithm::digest(
            "shared-fixture-member",
            &[
                declaration.as_str(),
                &ordinal.to_string(),
                normalized_identity,
            ],
        ))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FixtureGroupId(String);

impl FixtureGroupId {
    pub fn derive(suite_identity: &str, shared_state_identity: &str) -> Self {
        Self(algorithm::digest(
            "fixture-group",
            &[suite_identity, shared_state_identity],
        ))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}
