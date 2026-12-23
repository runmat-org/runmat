use super::*;

#[test]
fn exact_binding_lowerings_distinguish_structural_calls_and_dormant_templates() {
    assert!(has_executable_fusion(
        &runmat_builtins::MTIMES_CATALOG_ENTRY
    ));
    for entry in [
        &runmat_builtins::INT8_CATALOG_ENTRY,
        &runmat_builtins::MLDIVIDE_CATALOG_ENTRY,
        &runmat_builtins::MRDIVIDE_CATALOG_ENTRY,
        &runmat_builtins::MPOWER_CATALOG_ENTRY,
        &runmat_builtins::PROD_CATALOG_ENTRY,
        &runmat_builtins::NNZ_CATALOG_ENTRY,
        &runmat_builtins::ALL_CATALOG_ENTRY,
        &runmat_builtins::ANY_CATALOG_ENTRY,
    ] {
        assert!(!has_executable_fusion(entry), "{}", entry.identity.name);
        assert_eq!(entry.placement.fusion, BuiltinFusionPolicy::Boundary);
    }
    for entry in [
        &runmat_builtins::PROD_CATALOG_ENTRY,
        &runmat_builtins::NNZ_CATALOG_ENTRY,
        &runmat_builtins::ALL_CATALOG_ENTRY,
        &runmat_builtins::ANY_CATALOG_ENTRY,
    ] {
        let declaration = crate::builtins::common::spec::canonical_fusion_declaration(
            entry.binding_identity(&entry.bindings[0]),
        )
        .expect("retained canonical shader declaration");
        assert!(declaration.spec.reduction.is_some());
        assert!(declaration.reduction.is_none());
    }
    for entry in [
        &runmat_builtins::DEAL_CATALOG_ENTRY,
        &runmat_builtins::NAMEDARGS2CELL_CATALOG_ENTRY,
    ] {
        assert_eq!(
            entry.placement.accelerator,
            BuiltinAcceleratorPolicy::Forbidden
        );
        assert_eq!(
            entry.placement.residency,
            BuiltinResidencyPolicy::PreserveInputs
        );
    }
}
