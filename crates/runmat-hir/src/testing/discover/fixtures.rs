use std::collections::BTreeMap;

use runmat_test::descriptor::{
    FixtureDescriptor, FixtureScope, ProcedureDescriptor, ProcedureKind, SharedFixtureDeclaration,
};
use runmat_test::discovery::{
    MaterializationKind, MaterializationLimits, MaterializationRequest, MaterializationResponse,
    SharedFixtureRequest,
};
use runmat_test::identity::{FixtureGroupId, FixtureId};

use crate::{HirClass, HirFunction, MethodDeclaration};

use crate::testing::attributes;
use crate::testing::source::source_descriptor;
use crate::testing::{SemanticDiscoveryInput, SemanticTestSource};

pub(super) fn descriptor(
    source: &SemanticTestSource<'_>,
    suite_identity: &str,
    group_id: FixtureGroupId,
    class_name: &str,
    method: &MethodDeclaration,
    function: &HirFunction,
) -> Option<FixtureDescriptor> {
    let (scope, setup) = scope_and_direction(method)?;
    let semantic_path = format!("{class_name}/fixture/{}", method.name.0);
    let procedure = ProcedureDescriptor {
        semantic_path: semantic_path.clone(),
        display_name: method.name.0.clone(),
        kind: if setup {
            ProcedureKind::Fixture
        } else {
            ProcedureKind::Teardown
        },
        source: source_descriptor(source, semantic_path.clone(), function.span),
    };
    Some(FixtureDescriptor {
        id: FixtureId::derive(suite_identity, &semantic_path),
        group_id,
        display_name: method.name.0.clone(),
        scope,
        setup: setup.then_some(procedure.clone()),
        teardown: (!setup).then_some(procedure),
        dependencies: Vec::new(),
        shared_declaration: None,
    })
}

pub(super) fn is_fixture(method: &MethodDeclaration) -> bool {
    scope_and_direction(method).is_some()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn materialization(
    input: &SemanticDiscoveryInput<'_>,
    source: &SemanticTestSource<'_>,
    class: &HirClass,
    declaring_class: &str,
    receiving_suite: &str,
    group_id: &FixtureGroupId,
    next_declaration: &mut usize,
    materialized: &BTreeMap<&str, &MaterializationResponse>,
) -> (Vec<FixtureDescriptor>, Vec<MaterializationRequest>) {
    let mut fixtures = Vec::new();
    let mut pending = Vec::new();
    for attribute in class
        .declaration
        .declared_attributes
        .iter()
        .filter(|attribute| attribute.name.eq_ignore_ascii_case("SharedTestFixtures"))
    {
        let declaration_ordinal = *next_declaration;
        *next_declaration += 1;
        let expression = attribute.value.clone().unwrap_or_default();
        let semantic_path = format!("{declaring_class}/shared-fixtures");
        let declaration = source_descriptor(source, semantic_path.clone(), attribute.span);
        let request =
            FixtureId::derive_shared_declaration(receiving_suite, &declaration, &expression);
        // An empty metadata report does not prove that executing the
        // selected fixture expression would create no fixture instances.
        if let Some(response) = materialized
            .get(request.as_str())
            .filter(|response| !response.values.is_empty())
        {
            for (member_ordinal, value) in response.values.iter().enumerate() {
                fixtures.push(FixtureDescriptor {
                    id: FixtureId::derive_shared_member(
                        &request,
                        member_ordinal,
                        &value.normalized_identity,
                    ),
                    group_id: group_id.clone(),
                    display_name: value.name.clone(),
                    scope: FixtureScope::Class,
                    setup: None,
                    teardown: None,
                    dependencies: Vec::new(),
                    shared_declaration: Some(SharedFixtureDeclaration {
                        request: request.clone(),
                        source: declaration.clone(),
                        member_ordinal,
                        normalized_identity: value.normalized_identity.clone(),
                    }),
                });
            }
            continue;
        }
        pending.push(MaterializationRequest {
            id: request.as_str().to_owned(),
            program_revision: input.program_revision.clone(),
            kind: MaterializationKind::FixtureExpression,
            semantic_path,
            source: declaration,
            expression,
            limits: MaterializationLimits::default(),
            shared_fixture: Some(SharedFixtureRequest {
                group: group_id.clone(),
                declaration_ordinal,
            }),
        });
    }
    (fixtures, pending)
}

fn scope_and_direction(method: &MethodDeclaration) -> Option<(FixtureScope, bool)> {
    for (attribute, scope, setup) in [
        ("TestMethodSetup", FixtureScope::Test, true),
        ("TestMethodTeardown", FixtureScope::Test, false),
        ("TestClassSetup", FixtureScope::Class, true),
        ("TestClassTeardown", FixtureScope::Class, false),
    ] {
        if attributes::has(&method.declared_attributes, attribute) {
            return Some((scope, setup));
        }
    }
    None
}
