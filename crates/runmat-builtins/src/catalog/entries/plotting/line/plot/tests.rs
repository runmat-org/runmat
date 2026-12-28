use super::*;
use runmat_types::*;

#[test]
fn plot_contract_preserves_unknown_series_and_checks_output_arity() {
    for (class, invalid) in [(standard::AXES, false), (standard::FIGURE, true)] {
        let target = ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.into()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        }));
        let call = CallRequest {
            arguments: vec![target, ValueFact::unknown(DynamicReason::RuntimeValue)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::default(),
        };
        assert_eq!(
            !inference::infer(&call, &PLOT_CATALOG_ENTRY)
                .diagnostics
                .is_empty(),
            invalid
        );
    }
    let mut entries = Vec::new();
    extend_entries(&mut entries);
    let mut names = entries
        .iter()
        .map(|entry| entry.identity.name)
        .collect::<Vec<_>>();
    names.sort_unstable();
    assert_eq!(names, ["fplot", "fplot3", "geoplot", "plot"]);
    for count in [0, 1, 2, 3] {
        let request = CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
        };
        let mut geographic = request.clone();
        assert!(
            !crate::infer_catalog_call(&GEOPLOT_CATALOG_ENTRY, &geographic)
                .diagnostics
                .is_empty()
        );
        geographic
            .arguments
            .push(ValueFact::unknown(DynamicReason::RuntimeValue));
        let projected = crate::infer_catalog_call(&GEOPLOT_CATALOG_ENTRY, &geographic);
        assert_eq!(!projected.diagnostics.is_empty(), count > 1);
        let mut curve = geographic.clone();
        assert!(!crate::infer_catalog_call(&FPLOT3_CATALOG_ENTRY, &curve)
            .diagnostics
            .is_empty());
        curve
            .arguments
            .push(ValueFact::unknown(DynamicReason::RuntimeValue));
        let spatial = crate::infer_catalog_call(&FPLOT3_CATALOG_ENTRY, &curve);
        assert_eq!(!spatial.diagnostics.is_empty(), count > 1);
        if count == 1 {
            assert_eq!(spatial.outputs[0].shape, ShapeFact::Scalar);
        }
        let sampled = crate::infer_catalog_call(&FPLOT_CATALOG_ENTRY, &request);
        assert_eq!(!sampled.diagnostics.is_empty(), count > 2);
        let inferred = crate::infer_catalog_call(&PLOT_CATALOG_ENTRY, &request);
        assert_eq!(!inferred.diagnostics.is_empty(), count > 1);
        if count == 1 {
            let out = &inferred.outputs[0];
            assert!(
                matches!(&out.kind, ValueKindFact::Object(o) if o.runtime_class==Some(standard::GRAPHICS_LINE.into()) && o.handle_semantics==Some(true))
            );
            assert_eq!(out.shape, ShapeFact::from(vec![None, Some(1)]));
        }
        assert!(inferred.effects.0.contains(&EffectKind::UserInterface));
        assert!(inferred.effects.0.contains(&EffectKind::MaySuspend));
    }
    let empty = CallRequest {
        arguments: vec![],
        literals: LiteralContext::default(),
        outputs: OutputSelection::default(),
    };
    assert!(!inference::infer(&empty, &PLOT_CATALOG_ENTRY)
        .diagnostics
        .is_empty());
    assert_eq!(PLOT_INTEGER_CAPABILITIES[0].inputs[0].classes.len(), 8);
}
