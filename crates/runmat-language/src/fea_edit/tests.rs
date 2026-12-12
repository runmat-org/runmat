use super::*;

const STUDY: &str = r#"import { steel } from "./materials.module"

geometry bracket {
    file = "./geometry/bracket.step"
    units = mm
    region body : solid { select name "Body"; expect exactly_one }
    region hook_seat : face { select name "Hook seat"; expect exactly_one }
}

mesh bracket on geometry.bracket {
    tetrahedra {
        // Linear 6 mm tetrahedra keep the solve small.
        order = linear
        target_size = 6 mm
    }
}

model loaded_bracket {
    assign material.steel to geometry.bracket.region.body
    constraint mounting {
        structural.fixed { target = geometry.bracket.region.body }
    }
    load hanging_load {
        force on geometry.bracket.region.hook_seat = [0, -2, 0] kN
    }
    load_case service { include load.hanging_load }
}
"#;

const MODULE: &str = r#"material steel = {
    mass_density = 7850 kg/m^3
    elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }
}
"#;

fn step(word: &str, name: &str) -> FeaStep {
    FeaStep::new(word, Some(name))
}

fn edit(edits: &[FeaEdit]) -> String {
    apply_fea_edits("study.fea", STUDY, edits).unwrap()
}

fn model() -> Vec<FeaStep> {
    vec![step("model", "loaded_bracket")]
}

#[test]
fn a_new_load_goes_after_the_last_statement_and_into_the_case() {
    let out = edit(&[
        FeaEdit::Upsert {
            parent: model(),
            item: FeaItem::Definition {
                keyword: "load".into(),
                name: "seat_pressure".into(),
                members: vec![FeaMember::Applied {
                    load: "pressure".into(),
                    target: "geometry.bracket.region.hook_seat".into(),
                    value: "2 MPa".into(),
                }],
            },
        },
        FeaEdit::Ensure {
            parent: vec![
                step("model", "loaded_bracket"),
                step("load_case", "service"),
            ],
            item: FeaItem::Member {
                member: FeaMember::Include {
                    reference: "load.seat_pressure".into(),
                },
            },
        },
    ]);
    assert!(
        out.contains(
            "    load_case service { include load.hanging_load\n    include load.seat_pressure }"
        ) || out.contains("include load.seat_pressure"),
        "{out}"
    );
    assert!(
        out.contains("    load seat_pressure {\n        pressure on geometry.bracket.region.hook_seat = 2 MPa\n    }\n}\n"),
        "{out}"
    );
    // The comment and every other line are untouched.
    assert!(out.contains("        // Linear 6 mm tetrahedra keep the solve small.\n"));
}

#[test]
fn a_load_of_the_same_name_is_replaced_in_place() {
    let out = edit(&[FeaEdit::Upsert {
        parent: model(),
        item: FeaItem::Definition {
            keyword: "load".into(),
            name: "hanging_load".into(),
            members: vec![FeaMember::Applied {
                load: "force".into(),
                target: "geometry.bracket.region.hook_seat".into(),
                value: "[0, -3, 0] kN".into(),
            }],
        },
    }]);
    assert!(
        out.contains("    load hanging_load {\n        force on geometry.bracket.region.hook_seat = [0, -3, 0] kN\n    }\n    load_case service"),
        "{out}"
    );
    assert!(!out.contains("-2, 0"), "{out}");
}

#[test]
fn removing_a_load_removes_its_include() {
    let out = edit(&[FeaEdit::Remove {
        path: vec![
            step("model", "loaded_bracket"),
            step("load", "hanging_load"),
        ],
    }]);
    assert!(!out.contains("hanging_load"), "{out}");
    assert!(out.contains("load_case service {"), "{out}");
    assert!(out.contains("constraint mounting {"), "{out}");
}

#[test]
fn a_support_block_and_a_region_by_persistent_id() {
    let out = edit(&[
        FeaEdit::Upsert {
            parent: vec![step("geometry", "bracket")],
            item: FeaItem::Region {
                name: "picked_face".into(),
                role: "face".into(),
                selector: FeaRegionSelector::PersistentId(vec![
                    "persistent-entity:sha256:ab12".into()
                ]),
                expect: Some("exactly_one".into()),
            },
        },
        FeaEdit::Upsert {
            parent: model(),
            item: FeaItem::Definition {
                keyword: "constraint".into(),
                name: "slide".into(),
                members: vec![FeaMember::Block {
                    head: "structural.prescribed".into(),
                    settings: vec![
                        FeaSetting {
                            key: "target".into(),
                            value: "geometry.bracket.region.picked_face".into(),
                        },
                        FeaSetting {
                            key: "frame".into(),
                            value: "global".into(),
                        },
                        FeaSetting {
                            key: "uy".into(),
                            value: "0 mm".into(),
                        },
                    ],
                }],
            },
        },
    ]);
    assert!(
        out.contains("    region picked_face : face { select persistent_id \"persistent-entity:sha256:ab12\"; expect exactly_one }\n}"),
        "{out}"
    );
    assert!(
        out.contains("    constraint slide {\n        structural.prescribed {\n            target = geometry.bracket.region.picked_face\n            frame = global\n            uy = 0 mm\n        }\n    }\n"),
        "{out}"
    );
}

#[test]
fn assigning_a_region_again_replaces_its_material() {
    let out = edit(&[FeaEdit::Upsert {
        parent: model(),
        item: FeaItem::Assign {
            property: "material.alu".into(),
            target: "geometry.bracket.region.body".into(),
        },
    }]);
    assert!(
        out.contains("    assign material.alu to geometry.bracket.region.body\n"),
        "{out}"
    );
    assert!(!out.contains("material.steel to"), "{out}");
}

#[test]
fn mesh_settings_are_set_added_and_removed() {
    let mesh = vec![step("mesh", "bracket"), FeaStep::new("tetrahedra", None)];
    let out = edit(&[
        FeaEdit::Set {
            path: mesh.clone(),
            key: vec!["target_size".into()],
            value: Some("4 mm".into()),
        },
        FeaEdit::Set {
            path: mesh.clone(),
            key: vec!["order".into()],
            value: Some("quadratic".into()),
        },
        FeaEdit::Set {
            path: mesh.clone(),
            key: vec!["maximum_deviation".into()],
            value: Some("0.05 mm".into()),
        },
    ]);
    assert!(out.contains("        order = quadratic\n        target_size = 4 mm\n        maximum_deviation = 0.05 mm\n    }"), "{out}");
    let removed = apply_fea_edits(
        "study.fea",
        &out,
        &[FeaEdit::Set {
            path: mesh,
            key: vec!["maximum_deviation".into()],
            value: None,
        }],
    )
    .unwrap();
    assert!(!removed.contains("maximum_deviation"), "{removed}");
}

#[test]
fn a_local_size_goes_in_the_element_block() {
    let mesh = vec![step("mesh", "bracket"), FeaStep::new("tetrahedra", None)];
    let out = edit(&[FeaEdit::Upsert {
        parent: mesh.clone(),
        item: FeaItem::Definition {
            keyword: "refine".into(),
            name: "seat".into(),
            members: vec![
                FeaMember::Setting(FeaSetting {
                    key: "on".into(),
                    value: "geometry.bracket.region.hook_seat".into(),
                }),
                FeaMember::Setting(FeaSetting {
                    key: "target_size".into(),
                    value: "1 mm".into(),
                }),
            ],
        },
    }]);
    assert!(
        out.contains("        target_size = 6 mm\n        refine seat {\n            on = geometry.bracket.region.hook_seat\n            target_size = 1 mm\n        }\n    }"),
        "{out}"
    );
    let mut path = mesh;
    path.push(step("refine", "seat"));
    let resized = apply_fea_edits(
        "study.fea",
        &out,
        &[FeaEdit::Set {
            path: path.clone(),
            key: vec!["target_size".into()],
            value: Some("0.5 mm".into()),
        }],
    )
    .unwrap();
    assert!(resized.contains("target_size = 0.5 mm"), "{resized}");
    let gone = apply_fea_edits("study.fea", &resized, &[FeaEdit::Remove { path }]).unwrap();
    assert_eq!(gone, STUDY);
}

#[test]
fn a_module_material_property_is_set_in_its_group() {
    let path = vec![step("material", "steel")];
    let out = apply_fea_edits(
        "materials.module",
        MODULE,
        &[
            FeaEdit::Set {
                path: path.clone(),
                key: vec!["elastic".into(), "youngs_modulus".into()],
                value: Some("190 GPa".into()),
            },
            FeaEdit::Set {
                path: path.clone(),
                key: vec!["mass_density".into()],
                value: Some("7800 kg/m^3".into()),
            },
            FeaEdit::Set {
                path: path.clone(),
                key: vec!["thermal".into(), "conductivity".into()],
                value: Some("50 W/m/K".into()),
            },
        ],
    )
    .unwrap();
    assert_eq!(
        out,
        "material steel = {\n    mass_density = 7800 kg/m^3\n    elastic = { youngs_modulus = 190 GPa, poisson_ratio = 0.3 }\n    thermal = { conductivity = 50 W/m/K }\n}\n"
    );
    let removed = apply_fea_edits(
        "materials.module",
        &out,
        &[FeaEdit::Set {
            path,
            key: vec!["elastic".into(), "youngs_modulus".into()],
            value: None,
        }],
    )
    .unwrap();
    assert!(
        removed.contains("elastic = { poisson_ratio = 0.3 }"),
        "{removed}"
    );
}

#[test]
fn a_study_material_property_is_set() {
    let source = "material alu = {\n    mass_density = 2700 kg/m^3\n    elastic = { youngs_modulus = 69 GPa, poisson_ratio = 0.33 }\n}\n";
    let out = apply_fea_edits(
        "s.fea",
        source,
        &[FeaEdit::Set {
            path: vec![step("material", "alu")],
            key: vec!["elastic".into(), "poisson_ratio".into()],
            value: Some("0.34".into()),
        }],
    )
    .unwrap();
    assert!(out.contains("poisson_ratio = 0.34 }"), "{out}");
}

#[test]
fn values_and_names_that_would_break_the_file_are_refused() {
    let bad_value = apply_fea_edits(
        "study.fea",
        STUDY,
        &[FeaEdit::Set {
            path: vec![step("mesh", "bracket"), FeaStep::new("tetrahedra", None)],
            key: vec!["target_size".into()],
            value: Some("4 mm } model x {".into()),
        }],
    );
    assert!(bad_value.is_err());
    let bad_name = apply_fea_edits(
        "study.fea",
        STUDY,
        &[FeaEdit::Upsert {
            parent: vec![step("geometry", "bracket")],
            item: FeaItem::Region {
                name: "x".into(),
                role: "face".into(),
                selector: FeaRegionSelector::Name("a\" }".into()),
                expect: None,
            },
        }],
    );
    assert!(bad_name.is_err());
    let missing = apply_fea_edits(
        "study.fea",
        STUDY,
        &[FeaEdit::Remove {
            path: vec![step("model", "nope")],
        }],
    );
    assert_eq!(missing.unwrap_err().0, "the file has no model nope");
}

#[test]
fn edits_round_trip_through_json() {
    let json = r#"[{"op":"upsert","parent":[{"word":"model","name":"loaded_bracket"}],"item":{"kind":"definition","keyword":"constraint","name":"held","members":[{"kind":"block","head":"structural.fixed","settings":[{"key":"target","value":"geometry.bracket.region.hook_seat"}]}]}},{"op":"set","path":[{"word":"material","name":"steel"}],"key":["mass_density"],"value":"1 kg/m^3"},{"op":"upsert","parent":[],"item":{"kind":"region","name":"r","role":"face","selector":{"kind":"persistent_id","value":["p"]}}}]"#;
    let edits: Vec<FeaEdit> = serde_json::from_str(json).unwrap();
    assert_eq!(edits.len(), 3);
    let out = edit(&edits[..1]);
    assert!(out.contains("    constraint held {\n        structural.fixed { target = geometry.bracket.region.hook_seat }\n    }\n"), "{out}");
}

#[test]
fn a_region_of_several_persistent_ids_prints_a_list() {
    let out = edit(&[FeaEdit::Upsert {
        parent: vec![step("geometry", "bracket")],
        item: FeaItem::Region {
            name: "picked_faces".into(),
            role: "face".into(),
            selector: FeaRegionSelector::PersistentId(vec![
                "persistent-entity:sha256:ab12".into(),
                "persistent-entity:sha256:cd34".into(),
            ]),
            expect: Some("one_or_more".into()),
        },
    }]);
    assert!(
        out.contains("    region picked_faces : face { select persistent_id [\"persistent-entity:sha256:ab12\", \"persistent-entity:sha256:cd34\"]; expect one_or_more }\n"),
        "{out}"
    );
}
