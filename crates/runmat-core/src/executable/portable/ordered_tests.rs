use super::*;
use crate::{ExecutableRevision, ExecutableSource, ExecutableSourceMap, SourceMapEntry};
use runmat_execution::{Digest, ExecutableComponentKind, FunctionBindingOrigin};
use runmat_parser::{CompatMode, ParserOptions};
use runmat_static_analysis::frontend::{analyze_program_with_catalog_profile, FrontendProfile};
use runmat_types::{FunctionId, InteropManifest, ProgramSourceId};
use std::collections::HashSet;

fn compile_script(text: &str, profile: FrontendProfile) -> ExecutableUnit {
    let source = ExecutableSource::new("ordered-authority-fixture", "probe.m", text);
    let revision = ExecutableRevision::derive(
        &source,
        None,
        crate::program_environment(CompatMode::Matlab),
    );
    let primary = ProgramSourceId(0);
    let ast = runmat_parser::parse_with_profile(
        text,
        profile.parse_profile(ParserOptions::new(CompatMode::Matlab)),
    )
    .unwrap();
    let sources = vec![primary; ast.body.len()];
    let frontend = analyze_program_with_catalog_profile(
        &ast,
        &runmat_hir::LoweringContext::empty()
            .with_primary_source(primary)
            .with_top_level_sources(&sources),
        None,
        profile,
    );
    assert!(!frontend.has_errors(), "{:?}", frontend.diagnostics);
    let mut bytecode = frontend
        .bytecode
        .expect("compiler-issued bytecode and layout");
    // Attach the test source's genuine compiler revision at the same VM
    // boundary used by the Core source producer. No sidecar is constructed here.
    for body in bytecode.function_registry.functions.values_mut() {
        body.attach_compiler_binding_origin(
            FunctionBindingOrigin::from_revision(
                &revision.program_revision,
                body.portable_function,
            )
            .unwrap(),
        )
        .unwrap();
    }
    bytecode.bound_functions = bytecode.function_registry.functions.clone();
    let source_map = ExecutableSourceMap::new(vec![SourceMapEntry {
        source_id: primary,
        owner_identity: source.owner_identity.clone(),
        relative_path: source.relative_path.clone(),
        display_name: "probe.m".into(),
        full_path: None,
        text: source.text.to_string(),
        content_revision: Digest::sha256(text),
    }]);
    ExecutableUnit::new(
        source,
        revision,
        source_map,
        frontend.mir.unwrap(),
        frontend.facts.unwrap(),
        bytecode,
    )
    .unwrap()
}

fn tuple(envelope: &runmat_execution::ExecutableUnitEnvelope) -> (u16, u16, u16, u16) {
    let revisions = &envelope.manifest.revisions;
    (
        revisions.mir_schema,
        revisions.vm_layout_schema,
        revisions.bytecode_schema,
        revisions.function_registry_schema,
    )
}

#[test]
fn portable_encoder_selects_ordered_inputs_for_ignored_input_bodies() {
    let unit = compile_script(
        "x = 1;\nfunction y = named(a)\ny = a;\nend\nfunction y = skipped(~, a)\ny = a;\nend\n",
        FrontendProfile::default(),
    );
    let current = unit.compiled_current_body_ids().unwrap();
    let primary = Some(unit.primary_source_id().unwrap());
    let marked = *current
        .iter()
        .find(|id| unit.mir().bodies[id].abi.ordered_inputs.is_some())
        .unwrap();
    let mut subset = current.clone();
    assert!(subset.remove(&marked));
    assert!(!subset.is_empty());
    for selected in [&current, &subset] {
        let answer = unit
            .portable_primary_source_envelope_with_static_imports(
                selected,
                primary,
                InteropManifest::empty(),
                Vec::new(),
            )
            .unwrap();
        answer.validate().unwrap();
        let ordered = runmat_vm::InstructionWireRevision::OrderedInputs;
        let (mir, layout) = ordered.executable_layout_schemas();
        assert_eq!(
            tuple(&answer),
            (
                mir,
                layout,
                ordered.bytecode_schema(),
                ordered.function_registry_schema()
            )
        );
        let mir = answer.component(ExecutableComponentKind::Mir).unwrap();
        assert_eq!(mir.bytes, canonical_json(unit.mir()).unwrap());
        let registry: runmat_vm::FunctionRegistry = serde_json::from_slice(
            &answer
                .component(ExecutableComponentKind::FunctionRegistry)
                .unwrap()
                .bytes,
        )
        .unwrap();
        assert_eq!(
            &registry.functions.keys().copied().collect::<HashSet<_>>(),
            selected
        );
        runmat_vm::SelectedExecutableCode::admit(answer.canonical_bytes().unwrap().into())
            .expect("the ordered wire is admitted by ordinary executable admission");
    }
    unit.portable_envelope().unwrap();
    subset.insert(FunctionId(usize::MAX));
    assert!(unit
        .portable_primary_source_envelope(&subset, primary, InteropManifest::empty())
        .is_err());
}

#[test]
fn named_only_sources_keep_their_existing_wire() {
    let unit = compile_script(
        "x = 1;\nfunction y = named(a)\ny = a;\nend\n",
        FrontendProfile::default(),
    );
    let envelope = unit
        .portable_primary_source_envelope(
            &unit.compiled_current_body_ids().unwrap(),
            Some(unit.primary_source_id().unwrap()),
            InteropManifest::empty(),
        )
        .unwrap();
    assert_eq!(
        (
            envelope.manifest.revisions.mir_schema,
            envelope.manifest.revisions.vm_layout_schema
        ),
        (
            runmat_mir::MIR_SCHEMA_VERSION,
            runmat_vm::VM_LAYOUT_SCHEMA_VERSION
        )
    );
    assert_ne!(
        envelope.manifest.revisions.bytecode_schema,
        runmat_vm::InstructionWireRevision::OrderedInputs.bytecode_schema()
    );
}
