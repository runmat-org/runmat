use super::*;
use crate::BuiltinCatalogEntry;
use runmat_types::*;

fn request(arguments: Vec<ValueFact>, outputs: usize) -> CallRequest {
    CallRequest {
        arguments,
        literals: LiteralContext::new(vec![]),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
    }
}

fn scalar() -> ValueFact {
    ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }))
}

#[test]
fn gca_canonical_inference_preserves_handle_shapes_and_literal_sensitive_modes() {
    let numeric_kind = scalar().kind;
    let dense_scalar = ValueFact::proven(
        numeric_kind.clone(),
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(1)],
        },
        StorageFact::Dense,
    );
    for arguments in [vec![], vec![scalar()], vec![dense_scalar]] {
        let inferred = crate::catalog::inference::infer_catalog_call(
            &GCA_CATALOG_ENTRY,
            &request(arguments, 1),
        );
        assert!(inferred.diagnostics.is_empty());
        assert_eq!(inferred.outputs[0].kind, numeric_kind);
        assert_eq!(inferred.outputs[0].shape, ShapeFact::Scalar);
    }
    let string = ValueFact::scalar(ValueKindFact::String);
    let unknown_mode = crate::catalog::inference::infer_catalog_call(
        &GCA_CATALOG_ENTRY,
        &request(vec![string.clone()], 1),
    );
    assert!(unknown_mode.diagnostics.is_empty());
    assert_eq!(unknown_mode.outputs[0].kind, ValueKindFact::Unknown);
    let mut known_mode = request(vec![string], 1);
    known_mode.literals = LiteralContext::new(vec![LiteralValue::String("struct".into())]);
    let structure = crate::catalog::inference::infer_catalog_call(&GCA_CATALOG_ENTRY, &known_mode);
    assert!(structure.diagnostics.is_empty());
    assert!(matches!(
        structure.outputs[0].kind,
        ValueKindFact::Struct(_)
    ));
    let vector = ValueFact::proven(
        numeric_kind,
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Known(2)],
        },
        StorageFact::Dense,
    );
    for arguments in [vec![scalar(), scalar()], vec![vector]] {
        let inferred = crate::catalog::inference::infer_catalog_call(
            &GCA_CATALOG_ENTRY,
            &request(arguments, 1),
        );
        assert!(!inferred.diagnostics.is_empty());
    }
}

#[test]
fn every_axes_control_keeps_effects_when_results_are_discarded_and_rejects_two_outputs() {
    let cases: &[(&BuiltinCatalogEntry, usize)] = &[
        (&CAXIS_CATALOG_ENTRY, 0),
        (&CLIM_CATALOG_ENTRY, 0),
        (&COLORORDER_CATALOG_ENTRY, 0),
        (&GCA_CATALOG_ENTRY, 0),
        (&SUBPLOT_CATALOG_ENTRY, 3),
        (&XLIM_CATALOG_ENTRY, 0),
        (&XSCALE_CATALOG_ENTRY, 0),
        (&XTICKANGLE_CATALOG_ENTRY, 0),
        (&XTICKFORMAT_CATALOG_ENTRY, 0),
        (&XTICKLABELS_CATALOG_ENTRY, 0),
        (&XTICKS_CATALOG_ENTRY, 0),
        (&YLIM_CATALOG_ENTRY, 0),
        (&YSCALE_CATALOG_ENTRY, 0),
        (&YTICKANGLE_CATALOG_ENTRY, 0),
        (&YTICKFORMAT_CATALOG_ENTRY, 0),
        (&YTICKLABELS_CATALOG_ENTRY, 0),
        (&YTICKS_CATALOG_ENTRY, 0),
        (&ZLIM_CATALOG_ENTRY, 0),
    ];
    assert_eq!(cases.len(), 18);
    for &(entry, inputs) in cases {
        if entry
            .extensions
            .iter()
            .any(|ext| ext.id == AXES_CONTROL_SETTER_OUTPUT_EXTENSION.id)
        {
            for count in 0..=2 {
                assert_eq!(
                    entry.descriptor.accepts_counts(2, count),
                    count <= 1,
                    "{}",
                    entry.identity.name
                );
            }
        }
        let arguments = vec![scalar(); inputs];
        for output_count in [0, 1, 2] {
            let inferred = crate::catalog::inference::infer_catalog_call(
                entry,
                &request(arguments.clone(), output_count),
            );
            assert_eq!(
                !inferred.diagnostics.is_empty(),
                output_count > 1,
                "{} with {output_count} outputs",
                entry.identity.name,
            );
            assert!(inferred.effects.0.contains(&EffectKind::UserInterface));
            assert!(inferred.effects.0.contains(&EffectKind::HostCallback));
            if output_count == 0 {
                assert!(inferred.outputs.is_empty());
            }
        }
    }
}

#[test]
fn host_controls_do_not_claim_known_device_inputs() {
    // Exact native receiver classes are facts, not numeric aliases. Unknown
    // object identities remain deferred to the actual selected receiver owner.
    for entry in [
        &CAXIS_CATALOG_ENTRY,
        &CLIM_CATALOG_ENTRY,
        &XLIM_CATALOG_ENTRY,
        &YLIM_CATALOG_ENTRY,
        &ZLIM_CATALOG_ENTRY,
        &XSCALE_CATALOG_ENTRY,
        &YSCALE_CATALOG_ENTRY,
        &XTICKS_CATALOG_ENTRY,
        &YTICKS_CATALOG_ENTRY,
        &XTICKLABELS_CATALOG_ENTRY,
        &YTICKLABELS_CATALOG_ENTRY,
        &XTICKANGLE_CATALOG_ENTRY,
        &YTICKANGLE_CATALOG_ENTRY,
        &XTICKFORMAT_CATALOG_ENTRY,
        &YTICKFORMAT_CATALOG_ENTRY,
        &GCA_CATALOG_ENTRY,
        &COLORORDER_CATALOG_ENTRY,
    ] {
        for class in [standard::AXES, standard::FIGURE] {
            let target = ValueFact::scalar(ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(class.into()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            }));
            let expected_invalid = match entry.identity.name {
                "gca" => class != standard::FIGURE,
                "colororder" => false,
                _ => class != standard::AXES,
            };
            let inferred =
                crate::catalog::inference::infer_catalog_call(entry, &request(vec![target], 1));
            assert_eq!(
                !inferred.diagnostics.is_empty(),
                expected_invalid,
                "{} native {class:?}",
                entry.identity.name
            );
        }
    }
    // The actual style parsers flatten CharArray controls but do not accept a
    // StringArray as scalar mode text. Do not infer modes from payload alone.
    for entry in [
        &XLIM_CATALOG_ENTRY,
        &XSCALE_CATALOG_ENTRY,
        &GCA_CATALOG_ENTRY,
    ] {
        for (kind, shape, invalid) in [
            (
                ValueKindFact::Character,
                ShapeFact::from(vec![Some(4), Some(1)]),
                false,
            ),
            (
                ValueKindFact::String,
                ShapeFact::from(vec![Some(1), Some(1)]),
                true,
            ),
        ] {
            let value = ValueFact::proven(kind, shape, StorageFact::Dense);
            let inferred =
                crate::catalog::inference::infer_catalog_call(entry, &request(vec![value], 1));
            assert_eq!(
                !inferred.diagnostics.is_empty(),
                invalid,
                "{} text carrier",
                entry.identity.name
            );
        }
    }
    let mut device = scalar();
    device.residency = ResidencyFact::Device { provider: None };
    for entry in [
        &CAXIS_CATALOG_ENTRY,
        &CLIM_CATALOG_ENTRY,
        &COLORORDER_CATALOG_ENTRY,
        &GCA_CATALOG_ENTRY,
        &XLIM_CATALOG_ENTRY,
        &XSCALE_CATALOG_ENTRY,
        &XTICKANGLE_CATALOG_ENTRY,
        &XTICKFORMAT_CATALOG_ENTRY,
        &XTICKLABELS_CATALOG_ENTRY,
        &XTICKS_CATALOG_ENTRY,
        &YLIM_CATALOG_ENTRY,
        &YSCALE_CATALOG_ENTRY,
        &YTICKANGLE_CATALOG_ENTRY,
        &YTICKFORMAT_CATALOG_ENTRY,
        &YTICKLABELS_CATALOG_ENTRY,
        &YTICKS_CATALOG_ENTRY,
        &ZLIM_CATALOG_ENTRY,
    ] {
        let inferred =
            crate::catalog::inference::infer_catalog_call(entry, &request(vec![device.clone()], 1));
        assert!(
            !inferred.diagnostics.is_empty(),
            "{} admitted a known device control",
            entry.identity.name,
        );
    }
    let inferred = crate::catalog::inference::infer_catalog_call(
        &SUBPLOT_CATALOG_ENTRY,
        &request(vec![device, scalar(), scalar()], 1),
    );
    assert!(!inferred.diagnostics.is_empty());

    let row = ValueFact::proven(
        scalar().kind,
        ShapeFact::from(vec![Some(1), Some(3)]),
        StorageFact::Dense,
    );
    for entry in [
        &XSCALE_CATALOG_ENTRY,
        &YSCALE_CATALOG_ENTRY,
        &XTICKLABELS_CATALOG_ENTRY,
        &YTICKLABELS_CATALOG_ENTRY,
        &XTICKS_CATALOG_ENTRY,
        &YTICKS_CATALOG_ENTRY,
    ] {
        let inferred = crate::catalog::inference::infer_catalog_call(
            entry,
            &request(
                vec![row.clone(), ValueFact::unknown(DynamicReason::RuntimeValue)],
                1,
            ),
        );
        assert!(
            !inferred.diagnostics.is_empty(),
            "{} admitted a vector target",
            entry.identity.name
        );
    }
    // Angle/format setters deliberately support arrays of existing axes.
    for entry in [
        &XTICKANGLE_CATALOG_ENTRY,
        &YTICKANGLE_CATALOG_ENTRY,
        &XTICKFORMAT_CATALOG_ENTRY,
        &YTICKFORMAT_CATALOG_ENTRY,
    ] {
        let inferred = crate::catalog::inference::infer_catalog_call(
            entry,
            &request(
                vec![row.clone(), ValueFact::unknown(DynamicReason::RuntimeValue)],
                1,
            ),
        );
        assert!(
            inferred.diagnostics.is_empty(),
            "{} rejected an axes array setter",
            entry.identity.name
        );
    }
    for entry in [&XTICKS_CATALOG_ENTRY, &YTICKS_CATALOG_ENTRY] {
        let inferred =
            crate::catalog::inference::infer_catalog_call(entry, &request(vec![row.clone()], 1));
        assert!(inferred.diagnostics.is_empty());
        assert_eq!(inferred.outputs[0].kind, scalar().kind);
        assert_eq!(inferred.outputs[0].shape, row.shape);
        assert_eq!(inferred.outputs[0].residency, ResidencyFact::Host);
    }
    for entry in [&XTICKLABELS_CATALOG_ENTRY, &YTICKLABELS_CATALOG_ENTRY] {
        let query = crate::catalog::inference::infer_catalog_call(entry, &request(vec![], 1));
        assert!(matches!(query.outputs[0].kind, ValueKindFact::Cell(_)));
        assert_eq!(query.outputs[0].shape, ShapeFact::from(vec![Some(1), None]));
        assert_eq!(query.outputs[0].residency, ResidencyFact::Host);
        let mut mode = request(vec![ValueFact::scalar(ValueKindFact::String)], 1);
        mode.literals = LiteralContext::new(vec![LiteralValue::String("mode".into())]);
        let inferred = crate::catalog::inference::infer_catalog_call(entry, &mode);
        assert_eq!(inferred.outputs[0].kind, ValueKindFact::String);
        mode.arguments[0] = ValueFact::proven(
            ValueKindFact::String,
            ShapeFact::from(vec![Some(1), Some(1)]),
            StorageFact::Dense,
        );
        let inferred = crate::catalog::inference::infer_catalog_call(entry, &mode);
        assert!(
            matches!(inferred.outputs[0].kind, ValueKindFact::Cell(_)),
            "singleton StringArray content is labels, not a mode"
        );
        mode.arguments[0].storage = StorageFact::Unknown;
        let inferred = crate::catalog::inference::infer_catalog_call(entry, &mode);
        assert_eq!(
            inferred.outputs[0].kind,
            ValueKindFact::Unknown,
            "unknown carrier may be scalar text or StringArray labels"
        );
    }
}

#[test]
fn spatial_limits_accept_only_outward_automatic_endpoints() {
    use crate::infer_catalog_call;
    use LiteralValue::{Number as N, Unknown};
    let inf = f64::INFINITY;
    for entry in [
        &XLIM_CATALOG_ENTRY,
        &YLIM_CATALOG_ENTRY,
        &ZLIM_CATALOG_ENTRY,
        &CLIM_CATALOG_ENTRY,
        &CAXIS_CATALOG_ENTRY,
    ] {
        let spatial = matches!(entry.identity.name, "xlim" | "ylim" | "zlim");
        for explicit in [false, true] {
            for (lo, hi, valid) in [
                (N(-1.), N(1.), true),
                (N(-inf), N(10.), spatial),
                (N(0.), N(inf), spatial),
                (N(-inf), N(inf), spatial),
                (N(inf), Unknown, false),
                (Unknown, N(-inf), false),
                (Unknown, N(f64::NAN), false),
                (N(0.), Unknown, true),
                (N(1.), N(1.), false),
                (N(2.), N(1.), false),
            ] {
                for (rows, cols, literal) in [
                    (1, 2, LiteralValue::Vector(vec![lo.clone(), hi.clone()])),
                    (
                        1,
                        2,
                        LiteralValue::Matrix(vec![vec![lo.clone(), hi.clone()]]),
                    ),
                    (
                        2,
                        1,
                        LiteralValue::Matrix(vec![vec![lo.clone()], vec![hi.clone()]]),
                    ),
                ] {
                    let mut args = vec![];
                    let mut literals = vec![];
                    if explicit {
                        args.push(scalar());
                        literals.push(Unknown);
                    }
                    args.push(ValueFact::proven(
                        scalar().kind,
                        ShapeFact::from(vec![Some(rows), Some(cols)]),
                        StorageFact::Dense,
                    ));
                    literals.push(literal);
                    let mut call = request(args, 0);
                    call.literals = LiteralContext::new(literals);
                    let result = infer_catalog_call(entry, &call);
                    assert_eq!(
                        result.diagnostics.is_empty(),
                        valid,
                        "{} {:?} {:?}",
                        entry.identity.name,
                        call.literals,
                        result.diagnostics
                    );
                }
            }
        }
    }
}

#[test]
fn tick_formats_accept_one_string_or_character_row_and_angles_require_finite_scalars() {
    for (entry, format) in [
        (&XTICKFORMAT_CATALOG_ENTRY, true),
        (&YTICKFORMAT_CATALOG_ENTRY, true),
        (&XTICKANGLE_CATALOG_ENTRY, false),
        (&YTICKANGLE_CATALOG_ENTRY, false),
    ] {
        for (kind, shape, valid) in [
            (ValueKindFact::Character, vec![Some(4), Some(1)], false),
            (ValueKindFact::Character, vec![Some(1), Some(4)], format),
            (ValueKindFact::String, vec![Some(1), Some(1)], format),
            (ValueKindFact::String, vec![None, Some(2)], false),
            (scalar().kind, vec![None, Some(2)], false),
            (scalar().kind, vec![Some(1), None], true),
        ] {
            let value = ValueFact::proven(kind, ShapeFact::from(shape), StorageFact::Dense);
            let result = crate::infer_catalog_call(entry, &request(vec![value], 1));
            assert_eq!(
                result.diagnostics.is_empty(),
                valid,
                "{}",
                entry.identity.name
            );
        }
        for n in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut call = request(vec![scalar()], 1);
            call.literals = LiteralContext::new(vec![LiteralValue::Number(n)]);
            assert!(!crate::infer_catalog_call(entry, &call)
                .diagnostics
                .is_empty());
        }
    }
}
