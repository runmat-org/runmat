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

#[test]
fn staged_ordered_encoder_keeps_diagnostic_mir_without_widening_registry() {
    let unit = compile_script(
        "x = 1;\nfunction y = named(a)\ny = a;\nend\nfunction y = skipped(~, a)\ny = a;\nend\n",
        FrontendProfile::selected_ordered_inputs(),
    );
    let current = unit.compiled_current_body_ids().unwrap();
    let primary = Some(unit.primary_source_id().unwrap());
    assert!(!unit.is_selected_ordered_compiler_output());
    assert!(unit
        .staged_ordered_portable_primary_source_envelope(
            &current,
            primary,
            InteropManifest::empty()
        )
        .is_err());
    let unit = unit.with_selected_ordered_compiler_output().unwrap();
    let error = unit
        .portable_primary_source_envelope(&current, primary, InteropManifest::empty())
        .unwrap_err();
    assert!(error.contains("requires ordered executable input support"));
    assert!(unit.portable_envelope().is_err());
    let marked = *current
        .iter()
        .find(|id| unit.mir().bodies[id].abi.ordered_inputs.is_some())
        .unwrap();
    let mut subset = current.clone();
    assert!(subset.remove(&marked));
    assert!(!subset.is_empty());
    let stage = |selected| {
        unit.staged_ordered_portable_primary_source_envelope_with_static_imports(
            selected,
            primary,
            InteropManifest::empty(),
            Vec::new(),
        )
        .unwrap()
    };
    for selected in [&current, &subset] {
        let answer = stage(selected);
        answer.validate().unwrap();
        let revisions = &answer.manifest.revisions;
        assert_eq!(
            (
                revisions.mir_schema,
                revisions.vm_layout_schema,
                revisions.bytecode_schema,
                revisions.function_registry_schema
            ),
            (19, 6, 29, 21)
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
        assert_eq!(
            registry.functions.contains_key(&marked),
            selected.contains(&marked)
        );
        assert!(registry
            .functions
            .values()
            .all(|body| body.ordered_inputs.is_none()));
    }
    subset.insert(FunctionId(usize::MAX));
    assert!(unit
        .staged_ordered_portable_primary_source_envelope(&subset, primary, InteropManifest::empty())
        .is_err());
}

#[test]
fn selected_encoder_preserves_named_component_bytes() {
    let text = "x = 1;\nfunction y = named(a)\ny = a;\nend\n";
    let encode = |unit: &ExecutableUnit| {
        unit.portable_primary_source_envelope(
            &unit.compiled_current_body_ids().unwrap(),
            Some(unit.primary_source_id().unwrap()),
            InteropManifest::empty(),
        )
        .unwrap()
        .canonical_bytes()
        .unwrap()
    };
    let ordinary = compile_script(text, FrontendProfile::default());
    let unit = compile_script(text, FrontendProfile::selected_ordered_inputs())
        .with_selected_ordered_compiler_output()
        .unwrap();
    let staged = unit
        .staged_ordered_portable_primary_source_envelope(
            &unit.compiled_current_body_ids().unwrap(),
            Some(unit.primary_source_id().unwrap()),
            InteropManifest::empty(),
        )
        .unwrap();
    assert_eq!(staged.canonical_bytes().unwrap(), encode(&unit));
    assert_eq!(encode(&unit), encode(&ordinary));
}
