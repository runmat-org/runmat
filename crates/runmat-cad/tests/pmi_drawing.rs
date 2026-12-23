//! Semantic PMI on parts, and the drawing model's checks against the model it shows.

mod common;
use common::*;
use runmat_cad::assembly::bom::{Bom, BomItem, BomKind, BomRow};
use runmat_cad::assembly::model::{DefinitionRef, RelPath};
use runmat_cad::diagnostics::DiagCode;
use runmat_cad::drawing::*;
use runmat_cad::ids::{FilePath, PropertyName};
use runmat_cad::pmi::*;
use runmat_cad::refs::*;
use runmat_cad::units::Units;
use runmat_cad::value::{NoDynamicValues, ValueExpr};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn m01_pmi_resolves_by_reference_and_checks_semantics() {
    let env = Env::new();
    let doc = block();
    let r = env.regen(&doc);
    let pmi = PmiSet {
        datums: vec![
            DatumFeature {
                label: "A".into(),
                on: Reference::start_cap("body"),
            },
            DatumFeature {
                label: "B".into(),
                on: Reference::side("body", "s1", "l1"),
            },
        ],
        tolerances: vec![
            GeometricTolerance {
                name: "top_flat".into(),
                characteristic: Characteristic::Flatness,
                on: vec![Reference::end_cap("body")],
                tolerance: mm(0.05),
                diametral: false,
                modifier: MaterialCondition::Rfs,
                projected: None,
                datums: vec![],
            },
            GeometricTolerance {
                name: "top_parallel".into(),
                characteristic: Characteristic::Parallelism,
                on: vec![Reference::end_cap("body")],
                tolerance: mm(0.1),
                diametral: false,
                modifier: MaterialCondition::Rfs,
                projected: None,
                datums: vec![DatumReference {
                    label: "A".into(),
                    modifier: MaterialCondition::Rfs,
                }],
            },
        ],
        sizes: vec![SizeTolerance {
            name: "thickness".into(),
            on: vec![Reference::start_cap("body"), Reference::end_cap("body")],
            size: ValueExpr::Toleranced {
                nominal: Box::new(mm(10.0)),
                minus: Box::new(mm(0.1)),
                plus: Box::new(mm(0.1)),
            },
            fit: None,
        }],
        finishes: vec![SurfaceFinish {
            name: "top".into(),
            on: vec![Reference::end_cap("body")],
            ra: ValueExpr::qty(0.0016, "mm"),
            process: Some("milled".into()),
            lay: None,
            removal: Default::default(),
        }],
        ..Default::default()
    };
    let out = resolve_pmi(&doc, &pmi, &r, &Units, &NoDynamicValues);
    assert!(
        out.diagnostics.errors().next().is_none(),
        "{:?}",
        out.diagnostics
    );
    assert_eq!(
        out.tolerances["top_parallel"],
        vec![vec![EntityName::generated(
            "body",
            Role::EndCap,
            SourceTag::None
        )]]
    );
    assert_eq!(out.sizes["thickness"].len(), 2);
    // Broken semantics and a broken reference.
    let mut bad = pmi.clone();
    bad.tolerances[0].datums.push(DatumReference {
        label: "A".into(),
        modifier: MaterialCondition::Rfs,
    });
    bad.tolerances[1].datums.clear();
    bad.tolerances[1].modifier = MaterialCondition::Mmc;
    bad.datums.push(DatumFeature {
        label: "A".into(),
        on: Reference::end_cap("missing"),
    });
    let out = resolve_pmi(&doc, &bad, &r, &Units, &NoDynamicValues);
    assert_eq!(
        out.diagnostics.with_code(DiagCode::PmiInvalid).len(),
        3,
        "{:?}",
        out.diagnostics
    );
    assert_eq!(out.diagnostics.with_code(DiagCode::PmiReference).len(), 1);
}

struct Model;

impl ModelReferences for Model {
    fn resolve(&self, _: &ModelRef, r: &Reference) -> Result<Vec<Vec<EntityName>>, String> {
        match r {
            Reference::Name { name, .. } if name.maker().0 == "body" => {
                Ok(vec![vec![name.clone()]])
            }
            Reference::EdgesBetween { .. } => Ok(vec![vec![]]),
            _ => Err("is consumed by `cut2`".into()),
        }
    }
    fn property(&self, _: &ModelRef, name: &PropertyName) -> Option<String> {
        match name.as_str() {
            "part_number" => Some("BR-1".into()),
            "revision" => Some("C".into()),
            _ => None,
        }
    }
    fn occurrence(&self, _: &ModelRef, path: &RelPath) -> bool {
        path.to_string() == "bolts/b1"
    }
    fn resolve_in(
        &self,
        model: &ModelRef,
        path: &RelPath,
        r: &Reference,
    ) -> Result<Vec<Vec<EntityName>>, String> {
        assert_eq!(path.to_string(), "bolts/b1");
        self.resolve(model, r)
    }
    fn published_datums(&self, _: &ModelRef, _: &RelPath) -> Option<BTreeSet<String>> {
        Some(["grid_1".to_string(), "grid_2".to_string()].into())
    }
    fn pmi(&self, _: &ModelRef) -> (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>) {
        (
            ["top_parallel".to_string(), "web_symmetry".to_string()].into(),
            ["thickness".to_string()].into(),
            ["A".to_string()].into(),
        )
    }
    fn tolerance_characteristic(
        &self,
        _: &ModelRef,
        name: &str,
    ) -> Option<runmat_cad::pmi::Characteristic> {
        match name {
            "top_parallel" => Some(runmat_cad::pmi::Characteristic::Parallelism),
            "web_symmetry" => Some(runmat_cad::pmi::Characteristic::Symmetry),
            _ => None,
        }
    }
    fn bom(&self, _: &ModelRef) -> Option<Bom> {
        let item = |pn: &str| BomItem {
            kind: BomKind::Part,
            part_number: Some(pn.into()),
            definition: DefinitionRef::part("x.part", None),
            revision: None,
            configuration: "default".into(),
            material: None,
        };
        Some(Bom {
            variant: BTreeMap::new(),
            rows: vec![
                BomRow {
                    item: item("BR-1"),
                    quantity: 1,
                    paths: vec!["bracket".into()],
                },
                BomRow {
                    item: item("BT-6"),
                    quantity: 2,
                    paths: vec!["bolts/b1".into(), "bolts/b2".into()],
                },
            ],
            total_parts: 3,
            total_fasteners: 0,
        })
    }
}

fn drawing() -> DrawingDocument {
    let model = ModelRef {
        file: FilePath::new("rig.assembly"),
        configuration: None,
        variant: BTreeMap::new(),
    };
    let view = |name: &str, kind: ViewKind| View {
        name: name.into(),
        sheet: "s1".into(),
        model: model.clone(),
        kind,
        at: [100.0, 100.0],
        scale: None,
        display: Display::HiddenLines,
        exclude: vec![],
        exploded: None,
        title: None,
        centerlines: true,
        tangent_edges: None,
    };
    DrawingDocument {
        path: FilePath::new("rig.drawing"),
        formats: vec![SheetFormat {
            standard: Default::default(),
            units: Default::default(),
            name: "a3".into(),
            size: SheetSize::Iso { name: "A3".into() },
            title_block: vec![
                TitleField {
                    label: "Part number".into(),
                    source: FieldSource::Property {
                        name: "part_number".into(),
                    },
                },
                TitleField {
                    label: "Rev".into(),
                    source: FieldSource::Revision,
                },
                TitleField {
                    label: "Sheet".into(),
                    source: FieldSource::SheetNumber,
                },
                TitleField {
                    label: "Drawn".into(),
                    source: FieldSource::Property {
                        name: "drawn_by".into(),
                    },
                },
            ],
        }],
        sheets: vec![Sheet {
            name: "s1".into(),
            format: "a3".into(),
            scale: (1, 2),
            projection: Projection::ThirdAngle,
        }],
        views: vec![
            view(
                "front",
                ViewKind::Standard {
                    orientation: Orientation::Front,
                    frame: None,
                },
            ),
            view(
                "top",
                ViewKind::Projected {
                    from: "front".into(),
                    direction: ProjectDirection::Up,
                },
            ),
            view(
                "a_a",
                ViewKind::Section {
                    from: "front".into(),
                    plane: runmat_cad::model::PlaneRef::Face {
                        face: Reference::start_cap("body"),
                    },
                    label: "A".into(),
                    aligned: false,
                    offset: None,
                    keep_other_side: false,
                    vertical: false,
                },
            ),
            view(
                "b",
                ViewKind::Detail {
                    from: "a_a".into(),
                    center: Reference::end_cap("body"),
                    radius: mm(20.0),
                    label: "B".into(),
                },
            ),
        ],
        annotations: vec![
            Annotation {
                id: "d1".into(),
                view: "front".into(),
                kind: AnnotationKind::Dimension {
                    style: DimensionStyle::Linear,
                    references: vec![Reference::start_cap("body"), Reference::end_cap("body")],
                    pmi: Some("thickness".into()),
                    group: None,
                    reference: false,
                    basic: false,
                    condition: Default::default(),
                    occurrences: Vec::new(),
                },
                at: [0.0, 0.0],
            },
            Annotation {
                id: "g1".into(),
                view: "front".into(),
                kind: AnnotationKind::Gdt {
                    tolerance: "top_parallel".into(),
                },
                at: [0.0, 0.0],
            },
            Annotation {
                id: "b1".into(),
                view: "front".into(),
                kind: AnnotationKind::Balloon {
                    occurrence: RelPath::new(&["bolts", "b1"]),
                    table: "bom".into(),
                },
                at: [0.0, 0.0],
            },
            Annotation {
                id: "n1".into(),
                view: "top".into(),
                kind: AnnotationKind::Note {
                    text: "PART {part_number} REV {revision}".into(),
                    leader: None,
                    width: None,
                },
                at: [0.0, 0.0],
            },
        ],
        tables: vec![DrawingTable {
            name: "bom".into(),
            sheet: "s1".into(),
            kind: TableKind::Bom {
                view: "front".into(),
                include_fasteners: true,
                spec: Default::default(),
            },
            at: None,
        }],
    }
}

#[test]
fn d01_drawings_check_views_annotations_tables_and_title_blocks() {
    let d = drawing();
    let rep = check_drawing(&d, &Model);
    assert!(
        rep.diagnostics.errors().next().is_none(),
        "{:?}",
        rep.diagnostics
    );
    assert_eq!(
        rep.balloons["b1"], "2",
        "balloon numbers follow the BOM table"
    );
    assert_eq!(rep.resolved["d1"].len(), 2);
    let tb = &rep.title_blocks["s1"];
    assert_eq!(tb[0], ("Part number".to_string(), "BR-1".to_string()));
    assert_eq!(tb[1].1, "C");
    let warnings: Vec<&str> = rep
        .diagnostics
        .with_code(DiagCode::DrawingReference)
        .iter()
        .map(|d| d.message.as_str())
        .collect();
    assert_eq!(
        warnings,
        vec![
            "table `bom` shows `description`, which 2 item(s) do not have",
            "title block `Drawn` reads `drawn_by`, which the drawn model does not have",
        ],
        "the BOM table's description column and `drawn_by` are missing (warnings)"
    );
}

#[test]
fn d03_an_asme_sheet_refuses_the_frames_y14_5_2018_withdrew() {
    use runmat_cad::drawing::standard::DrawingStandard;
    let mut d = drawing();
    let frame = d.annotations.iter_mut().find(|a| a.id == "g1").unwrap();
    frame.kind = AnnotationKind::Gdt {
        tolerance: "web_symmetry".into(),
    };
    // ISO 1101 keeps symmetry.
    assert!(check_drawing(&d, &Model)
        .diagnostics
        .errors()
        .next()
        .is_none());
    d.formats[0].standard = DrawingStandard::Asme;
    let rep = check_drawing(&d, &Model);
    let errors: Vec<&str> = rep
        .diagnostics
        .errors()
        .map(|d| d.message.as_str())
        .collect();
    assert_eq!(
        errors,
        vec!["GD&T frame `g1` shows `web_symmetry`: ASME Y14.5-2018 withdrew the symmetry tolerance; use position or profile of a surface"]
    );
    // The text form carries the standard and reads back.
    let printed = runmat_cad::syntax::print_drawing(&d, &[]).expect("prints");
    assert!(printed.contains("standard = asme"), "{printed}");
    let back: runmat_cad::drawing::SheetFormat =
        serde_json::from_value(serde_json::to_value(&d.formats[0]).unwrap()).unwrap();
    assert_eq!(back.standard, DrawingStandard::Asme);
}

#[test]
fn d02_broken_references_are_reported_with_view_and_annotation() {
    let mut d = drawing();
    d.annotations.push(Annotation {
        id: "d2".into(),
        view: "b".into(),
        kind: AnnotationKind::Dimension {
            style: DimensionStyle::Radius,
            references: vec![Reference::end_cap("cut1")],
            pmi: None,
            group: None,
            reference: true,
            basic: false,
            condition: Default::default(),
            occurrences: Vec::new(),
        },
        at: [0.0, 0.0],
    });
    d.annotations.push(Annotation {
        id: "g2".into(),
        view: "front".into(),
        kind: AnnotationKind::Gdt {
            tolerance: "nope".into(),
        },
        at: [0.0, 0.0],
    });
    d.views.push(View {
        name: "loop".into(),
        sheet: "s1".into(),
        model: d.views[0].model.clone(),
        kind: ViewKind::Projected {
            from: "loop".into(),
            direction: ProjectDirection::Left,
        },
        at: [0.0, 0.0],
        scale: None,
        display: Display::VisibleLines,
        exclude: vec![],
        exploded: None,
        title: None,
        centerlines: true,
        tangent_edges: None,
    });
    let rep = check_drawing(&d, &Model);
    let refs: Vec<&str> = rep
        .diagnostics
        .with_code(DiagCode::DrawingReference)
        .iter()
        .map(|x| x.message.as_str())
        .collect();
    assert!(
        refs.iter()
            .any(|m| m.contains("`d2`") && m.contains("consumed by")),
        "{:?}",
        refs
    );
    assert!(refs.iter().any(|m| m.contains("`nope`")));
    assert!(
        !rep.resolved.contains_key("d2"),
        "dangling annotations are kept but unresolved"
    );
    assert_eq!(rep.diagnostics.with_code(DiagCode::DrawingView).len(), 1);
}

#[test]
fn d04_assembly_view_annotations_resolve_on_their_occurrences() {
    let b1 = RelPath::new(&["bolts", "b1"]);
    let dim = |id: &str, occurrences: Vec<RelPath>| Annotation {
        id: id.into(),
        view: "front".into(),
        kind: AnnotationKind::Dimension {
            style: DimensionStyle::Linear,
            references: vec![Reference::start_cap("body"), Reference::end_cap("body")],
            pmi: None,
            group: None,
            reference: false,
            basic: false,
            condition: Default::default(),
            occurrences,
        },
        at: [0.0, 0.0],
    };
    let mut d = drawing();
    d.annotations = vec![
        dim("on_b1", vec![b1.clone(), b1.clone()]),
        dim("one_short", vec![b1.clone()]),
        dim("on_b9", vec![b1.clone(), RelPath::new(&["bolts", "b9"])]),
        Annotation {
            id: "slab".into(),
            view: "front".into(),
            kind: AnnotationKind::Level {
                label: "T.O. SLAB".into(),
                on: Some(Reference::end_cap("body")),
                datum: None,
                occurrence: b1.clone(),
            },
            at: [0.0, 0.0],
        },
        Annotation {
            id: "floor".into(),
            view: "front".into(),
            kind: AnnotationKind::Level {
                label: "FLOOR".into(),
                on: None,
                datum: Some("grid_2".into()),
                occurrence: b1.clone(),
            },
            at: [0.0, 0.0],
        },
        Annotation {
            id: "both".into(),
            view: "front".into(),
            kind: AnnotationKind::Level {
                label: "BOTH".into(),
                on: Some(Reference::end_cap("body")),
                datum: Some("grid_2".into()),
                occurrence: b1.clone(),
            },
            at: [0.0, 0.0],
        },
        Annotation {
            id: "grids".into(),
            view: "front".into(),
            kind: AnnotationKind::Grids {
                occurrence: b1.clone(),
                datums: vec!["grid_1".into(), "grid_9".into()],
                labels: vec!["1".into(), "9".into()],
            },
            at: [0.0, 0.0],
        },
        Annotation {
            id: "swing".into(),
            view: "front".into(),
            kind: AnnotationKind::DoorSwing {
                door: RelPath::new(&["doors", "d1"]),
                hinge: Hinge::Start,
                swing: Swing::Positive,
            },
            at: [0.0, 0.0],
        },
    ];
    let rep = check_drawing(&d, &Model);
    for id in ["on_b1", "slab", "floor"] {
        assert!(rep.resolved.contains_key(id), "{id} didn't resolve");
    }
    for id in ["one_short", "on_b9", "grids", "swing", "both"] {
        assert!(!rep.resolved.contains_key(id), "{id} resolved");
    }
    let messages: Vec<String> = rep
        .diagnostics
        .diagnostics
        .iter()
        .map(|d| d.message.clone())
        .collect();
    let has = |m: &str| messages.iter().any(|x| x.contains(m));
    assert!(has("names 1 occurrences for 2 references"), "{messages:#?}");
    assert!(
        has("on `bolts/b9` is on an occurrence the model doesn't have"),
        "{messages:#?}"
    );
    assert!(
        has("`bolts/b1` publishes no datum `grid_9`"),
        "{messages:#?}"
    );
    assert!(
        has("`doors/d1`, which is not in the model"),
        "{messages:#?}"
    );
    assert!(has("level `both` takes a face"), "{messages:#?}");
}
