use std::collections::BTreeMap;

use runmat_test::descriptor::ProcedureKind;
use runmat_test::discovery::{
    DiscoveredSuite, DiscoveryDiagnostic, DiscoveryDiagnosticSeverity, MaterializationResponse,
    TestDiscovery,
};
use runmat_test::identity::{FixtureGroupId, SuiteId};

use crate::{
    DefPath, DefPathSegment, FunctionId, HirFunction, MethodDeclaration, PackageName,
    QualifiedName, SymbolName,
};

use super::{cross_product_parameters, def_path_string, descriptor};
use super::{fixtures, lineage};
use crate::testing::attributes;
use crate::testing::parameters::{class_parameter_sets, ClassPropertyInput};
use crate::testing::source::source_descriptor;
use crate::testing::{SemanticDiscoveryInput, SemanticTestSource};

pub(super) fn discover(
    input: &SemanticDiscoveryInput<'_>,
    revision_identity: &str,
    materialized: &BTreeMap<&str, &MaterializationResponse>,
    discovery: &mut TestDiscovery,
) {
    let records = lineage::class_records(input.sources);
    let by_name = lineage::by_name(&records);

    for (record_index, record) in records.iter().enumerate() {
        let lineage =
            match lineage::test_case_lineage(record_index, &records, &by_name, input.sources) {
                lineage::Lineage::TestCase(lineage) => lineage,
                lineage::Lineage::NotTestCase => continue,
                lineage::Lineage::Invalid { code, message } => {
                    let source = &input.sources[record.source_index];
                    let class = &source.assembly.classes[record.class_index];
                    discovery.diagnostics.push(DiscoveryDiagnostic {
                        code: code.into(),
                        message,
                        severity: DiscoveryDiagnosticSeverity::Error,
                        source: Some(source_descriptor(
                            source,
                            record.name.clone(),
                            class.declaration.span,
                        )),
                    });
                    continue;
                }
            };
        let source = &input.sources[record.source_index];
        let class = &source.assembly.classes[record.class_index];
        let semantic_suite = format!(
            "{}/{}#class:{}",
            source.owner_identity,
            source.relative_source_identity.replace('\\', "/"),
            record.name
        );
        let mut class_tags = Vec::new();
        let mut methods =
            BTreeMap::<String, (&SemanticTestSource<'_>, &MethodDeclaration, &HirFunction)>::new();
        // Keyed by method name: a subclass method overrides an inherited
        // fixture of the same name, so the fixture runs once.
        let mut fixture_methods = BTreeMap::new();
        let mut properties =
            BTreeMap::<String, (&SemanticTestSource<'_>, ClassPropertyInput)>::new();
        let mut ancestors = Vec::new();
        for ancestor_index in lineage {
            let ancestor_record = &records[ancestor_index];
            let ancestor_source = &input.sources[ancestor_record.source_index];
            let ancestor = &ancestor_source.assembly.classes[ancestor_record.class_index];
            class_tags.extend(attributes::tags(&ancestor.declaration.declared_attributes));
            for property in &ancestor.declaration.properties {
                properties.insert(
                    property.name.0.to_ascii_lowercase(),
                    (
                        ancestor_source,
                        ClassPropertyInput {
                            declaration: property.clone(),
                            default: ancestor.property_default(&property.name).cloned(),
                        },
                    ),
                );
            }
            ancestors.push((ancestor_source, ancestor, ancestor_record.name.as_str()));
            for method in &ancestor.declaration.methods {
                let Some(function) = function_by_id(ancestor_source, method.function) else {
                    continue;
                };
                let key = method.name.0.to_ascii_lowercase();
                methods.insert(key.clone(), (ancestor_source, method, function));
                if fixtures::is_fixture(method) {
                    fixture_methods.insert(
                        key,
                        (
                            ancestor_source,
                            ancestor_record.name.as_str(),
                            method,
                            function,
                        ),
                    );
                } else {
                    fixture_methods.remove(&key);
                }
            }
        }
        class_tags.sort();
        class_tags.dedup();

        let pending_before = discovery.pending_materialization.len();
        let mut parameter_cache = BTreeMap::new();
        // Each class setup parameter combination owns one receiver, setup
        // and teardown. Method and test parameters vary within that lifetime.
        let class_parameters = properties
            .values()
            .filter(|(_, property)| {
                attributes::has(
                    &property.declaration.declared_attributes,
                    "ClassSetupParameter",
                )
            })
            .map(|(_, property)| property.declaration.name.0.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let mut activation_indices = BTreeMap::new();
        let mut activations = Vec::new();
        for (_, (method_source, method, function)) in methods {
            if !attributes::has(&method.declared_attributes, "Test") {
                continue;
            }
            let ordered = match function.abi.ordered_input_layout(function.id) {
                Ok(layout) => layout,
                Err(message) => {
                    discovery.diagnostics.push(DiscoveryDiagnostic {
                        code: "runmat:test:InvalidInputs".into(),
                        message,
                        severity: DiscoveryDiagnosticSeverity::Error,
                        source: Some(source_descriptor(
                            method_source,
                            method.name.0.clone(),
                            function.span,
                        )),
                    });
                    continue;
                }
            };
            let skip_receiver = usize::from(!ordered.as_ref().is_some_and(|layout| {
                matches!(
                    layout.fixed().first(),
                    Some(runmat_types::FunctionInputTarget::Ignore)
                )
            }));
            let inputs = &function.abi.fixed_inputs;
            let parameters = method_source
                .assembly
                .bindings
                .iter()
                .filter(|b| inputs.iter().skip(skip_receiver).any(|id| *id == b.id))
                .map(|b| b.name.0.as_str())
                .collect::<std::collections::BTreeSet<_>>();
            let mut parameter_sets = vec![Vec::new()];
            for (key, (parameter_source, property)) in &properties {
                let declaration = &property.declaration;
                if attributes::has(&declaration.declared_attributes, "TestParameter")
                    && !parameters.contains(declaration.name.0.as_str())
                {
                    continue;
                }
                let sets = parameter_cache.entry(key).or_insert_with(|| {
                    let (sets, pending) = class_parameter_sets(
                        parameter_source,
                        &record.name,
                        std::slice::from_ref(property),
                        &input.program_revision,
                        materialized,
                    );
                    discovery.pending_materialization.extend(pending);
                    sets
                });
                parameter_sets = cross_product_parameters(parameter_sets, sets.clone());
            }
            let mut tags = class_tags.clone();
            tags.extend(attributes::tags(&method.declared_attributes));
            tags.sort();
            tags.dedup();
            for parameters in &parameter_sets {
                let identity = parameters
                    .iter()
                    .filter(|p| class_parameters.contains(p.name.as_str()))
                    .map(|p| p.id.as_str())
                    .collect::<Vec<_>>()
                    .join(",");
                let index = activation_indices
                    .entry(identity)
                    .or_insert_with_key(|key| {
                        let path = if key.is_empty() {
                            semantic_suite.clone()
                        } else {
                            format!("{semantic_suite}/class-setup:{key}")
                        };
                        let suite_id = SuiteId::derive(revision_identity, &path);
                        let group_id = FixtureGroupId::derive(suite_id.as_str(), &record.name);
                        activations.push((suite_id, group_id, Vec::new()));
                        activations.len() - 1
                    });
                let (suite_id, group_id, tests) = &mut activations[*index];
                let parameter_suffix = if parameters.is_empty() {
                    String::new()
                } else {
                    format!(
                        "[{}]",
                        parameters
                            .iter()
                            .map(|parameter| {
                                format!("{}={}", parameter.name, parameter.normalized_identity)
                            })
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                };
                let path = DefPath {
                    package: PackageName(method_source.owner_identity.to_owned()),
                    module: QualifiedName(vec![SymbolName(record.name.clone())]),
                    item: vec![
                        DefPathSegment::Class(SymbolName(record.name.clone())),
                        DefPathSegment::Method(SymbolName(method.name.0.clone())),
                    ],
                };
                tests.push(descriptor(
                    method_source,
                    suite_id.clone(),
                    group_id.clone(),
                    "class-method",
                    def_path_string(&path),
                    format!("{}/{}{}", record.name, method.name.0, parameter_suffix),
                    ProcedureKind::Method,
                    function.span,
                    parameters.clone(),
                    tags.clone(),
                ));
            }
        }
        // A fixture declaration can require materialization even when
        // its declaring base has no local test methods.
        if activations.is_empty() {
            let suite_id = SuiteId::derive(revision_identity, &semantic_suite);
            let group_id = FixtureGroupId::derive(suite_id.as_str(), &record.name);
            activations.push((suite_id, group_id, Vec::new()));
        }
        for (suite_id, group_id, mut tests) in activations {
            let mut fixtures = fixture_methods
                .values()
                .copied()
                .filter_map(|(method_source, declaring_class, method, function)| {
                    fixtures::descriptor(
                        method_source,
                        suite_id.as_str(),
                        group_id.clone(),
                        declaring_class,
                        method,
                        function,
                    )
                })
                .collect::<Vec<_>>();
            let mut next_shared_declaration = 0;
            for &(ancestor_source, ancestor, declaring_class) in &ancestors {
                let (ancestor_fixtures, pending) = fixtures::materialization(
                    input,
                    ancestor_source,
                    ancestor,
                    declaring_class,
                    suite_id.as_str(),
                    &group_id,
                    &mut next_shared_declaration,
                    materialized,
                );
                fixtures.extend(ancestor_fixtures);
                discovery.pending_materialization.extend(pending);
            }
            if tests.is_empty() && discovery.pending_materialization.len() == pending_before {
                continue;
            }
            fixtures.sort_by(|left, right| left.id.cmp(&right.id));
            tests.sort_by(|a, b| {
                let a = &a.procedure.source;
                let b = &b.procedure.source;
                (&a.relative_path, a.span.start_byte).cmp(&(&b.relative_path, b.span.start_byte))
            });
            discovery.suites.push(DiscoveredSuite {
                id: suite_id,
                fixture_group_id: group_id,
                display_name: record.name.clone(),
                source: source_descriptor(source, record.name.clone(), class.declaration.span),
                fixtures,
                tests,
            });
        }
    }
}

fn function_by_id<'a>(
    source: &'a SemanticTestSource<'_>,
    id: FunctionId,
) -> Option<&'a HirFunction> {
    source
        .assembly
        .functions
        .iter()
        .find(|function| function.id == id)
}
