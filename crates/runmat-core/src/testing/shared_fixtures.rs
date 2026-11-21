use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::RootedValue;
use runmat_runtime::testing::{ActivePathFixture, RetainedPathFixture};
use runmat_test::descriptor::{FixtureDescriptor, FixtureScope, SharedFixtureDeclaration};
use runmat_test::discovery::{MaterializationKind, MaterializationRequest, TestDiscovery};
use runmat_test::identity::{FixtureGroupId, FixtureId};
use runmat_test::TestDomainError;
use runmat_value::Value;

use super::source_catalog::TestSourceCatalog;
use crate::{InvocationControl, RunMatSession};

#[derive(Default)]
pub(super) struct SharedFixtures {
    groups: BTreeMap<FixtureGroupId, Vec<RetainedPathFixture>>,
    pub(super) retained: BTreeSet<FixtureId>,
}

impl SharedFixtures {
    pub(super) async fn materialize(
        session: &mut RunMatSession,
        catalog: &TestSourceCatalog,
        discovery: &mut TestDiscovery,
        control: &InvocationControl,
    ) -> Result<Self, TestDomainError> {
        let mut resolved = Self::default();
        if discovery.pending_materialization.is_empty() {
            return Ok(resolved);
        }
        // Select all requirements before invoking a constructor. Unsupported
        // dynamic parameter expressions are a separate bounded host.
        let mut selected = BTreeMap::<_, Vec<_>>::new();
        for request in std::mem::take(&mut discovery.pending_materialization) {
            let group = request
                .shared_fixture
                .as_ref()
                .filter(|_| {
                    request.kind == MaterializationKind::FixtureExpression
                        && request.program_revision == discovery.program_revision
                })
                .ok_or_else(|| {
                    invalid("test discovery has unmaterialized parameters or other requirements")
                })?;
            let Some(suite) = discovery
                .suites
                .iter()
                .find(|suite| suite.fixture_group_id == group.group)
            else {
                continue;
            };
            let identity = FixtureId::derive_shared_declaration(
                suite.id.as_str(),
                &request.source,
                &request.expression,
            );
            if identity.as_str() != request.id.as_str() {
                return Err(invalid(
                    "shared fixture request has a different receiving class",
                ));
            }
            selected.entry(group.group.clone()).or_default().push((
                group.declaration_ordinal,
                identity,
                request,
            ));
        }
        for (group, mut declarations) in selected {
            declarations.sort_by_key(|(ordinal, _, _)| *ordinal);
            if declarations
                .iter()
                .enumerate()
                .any(|(expected, (ordinal, _, _))| expected != *ordinal)
            {
                return Err(invalid(
                    "shared fixture declaration order is incomplete or ambiguous",
                ));
            }
            let suite = discovery
                .suites
                .iter_mut()
                .find(|suite| suite.fixture_group_id == group)
                .expect("request selected exactly one receiving group");
            let fixtures = resolved.groups.entry(group.clone()).or_default();
            for (_, declaration, request) in declarations {
                Self::materialize_declaration(
                    fixtures,
                    &mut suite.fixtures,
                    &mut resolved.retained,
                    session,
                    catalog,
                    control,
                    &group,
                    declaration,
                    &request,
                )
                .await?;
            }
        }
        Ok(resolved)
    }

    #[allow(clippy::too_many_arguments)]
    async fn materialize_declaration(
        fixtures: &mut Vec<RetainedPathFixture>,
        descriptors: &mut Vec<FixtureDescriptor>,
        retained: &mut BTreeSet<FixtureId>,
        session: &mut RunMatSession,
        catalog: &TestSourceCatalog,
        control: &InvocationControl,
        group: &FixtureGroupId,
        declaration: FixtureId,
        request: &MaterializationRequest,
    ) -> Result<(), TestDomainError> {
        let source = catalog
            .executable_source(&request.source)
            .map_err(invalid)?;
        let values = session
            .evaluate_test_fixture_declaration(source, catalog.snapshot(), request, control)
            .await
            .map_err(|error| invalid(error.to_string()))?;
        let members = match values.value() {
            Value::Cell(values) => values.data(),
            Value::ObjectArray(values) => values.data(),
            value @ Value::HandleObject(_) => std::slice::from_ref(value),
            _ => {
                return Err(invalid(
                    "SharedTestFixtures must produce a vector of live supported fixtures",
                ))
            }
        };
        if members.len() > request.limits.max_values as usize {
            return Err(invalid(
                "SharedTestFixtures exceeds the selected fixture count limit",
            ));
        }
        for (ordinal, member) in members.iter().enumerate() {
            let fixture = RetainedPathFixture::capture(session.runtime_context(), member)
                .map_err(|error| invalid(error.to_string()))?;
            let kind = "matlab.unittest.fixtures.PathFixture";
            let id = FixtureId::derive_shared_member(&declaration, ordinal, kind);
            if !retained.insert(id.clone()) {
                return Err(invalid(
                    "shared fixture declaration produced duplicate members",
                ));
            }
            descriptors.push(FixtureDescriptor {
                id,
                group_id: group.clone(),
                display_name: kind.into(),
                scope: FixtureScope::Class,
                setup: None,
                teardown: None,
                dependencies: Vec::new(),
                shared_declaration: Some(SharedFixtureDeclaration {
                    request: declaration.clone(),
                    source: request.source.clone(),
                    member_ordinal: ordinal,
                    normalized_identity: kind.into(),
                }),
            });
            fixtures.push(fixture);
        }
        Ok(())
    }

    pub(super) fn group(&self, id: &FixtureGroupId) -> &[RetainedPathFixture] {
        self.groups.get(id).map(Vec::as_slice).unwrap_or_default()
    }
}

#[derive(Default)]
pub(super) struct ActiveSharedFixtures<'a> {
    compared: &'a [RetainedPathFixture],
    active: Vec<ActivePathFixture<'a>>,
    receivers: Rc<[RootedValue]>,
}

impl<'a> ActiveSharedFixtures<'a> {
    pub(super) async fn select(
        &mut self,
        runtime: &RuntimeContext,
        fixtures: &'a [RetainedPathFixture],
        prebuilt: &'a [RetainedPathFixture],
    ) -> Result<(), TestDomainError> {
        // A consecutive selected class with the same setup contract shares
        // the actual retained instance and its live scope.
        if self.compared.len() == fixtures.len()
            && self
                .compared
                .iter()
                .zip(fixtures)
                .all(|(left, right)| left.compatible_with(right))
        {
            return Ok(());
        }
        self.finish()?;
        for fixture in fixtures {
            self.active.push(
                fixture
                    .activate(runtime, prebuilt)
                    .await
                    .map_err(|error| invalid(error.to_string()))?,
            );
        }
        self.compared = fixtures;
        self.receivers = self
            .active
            .iter()
            .map(ActivePathFixture::retained_receiver)
            .collect();
        Ok(())
    }

    pub(super) fn retained_receivers(&self) -> Rc<[RootedValue]> {
        Rc::clone(&self.receivers)
    }

    pub(super) fn finish(&mut self) -> Result<(), TestDomainError> {
        self.compared = &[];
        self.receivers = Rc::default();
        let mut failed = None;
        while let Some(fixture) = self.active.pop() {
            if let Err(error) = fixture.finish() {
                failed.get_or_insert(error);
            }
        }
        failed.map_or(Ok(()), |error| Err(invalid(error.to_string())))
    }
}

impl Drop for ActiveSharedFixtures<'_> {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

fn invalid(reason: impl Into<String>) -> TestDomainError {
    TestDomainError::InvalidField {
        field: "fixtures.shared_declaration",
        reason: reason.into(),
    }
}
