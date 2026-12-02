use super::class_fixture::{class_script, visibility};
use super::*;

#[test]
fn class_wire_revision_defaults_match_the_current_schema() {
    assert_eq!(
        crate::InstructionWireRevision::default().bytecode_schema(),
        BYTECODE_SCHEMA_VERSION
    );
    assert_eq!(
        crate::InstructionWireRevision::default().function_registry_schema(),
        FUNCTION_REGISTRY_SCHEMA_VERSION
    );
}

#[test]
fn class_display_attributes_round_trip_in_scripts_and_registries() {
    let script = class_script;
    let attribute_cases = [
        None,
        Some(runmat_types::DisplayAttributeFacts {
            is_hidden: Some(false),
            is_abstract: Some(false),
        }),
        Some(runmat_types::DisplayAttributeFacts {
            is_hidden: Some(true),
            is_abstract: Some(true),
        }),
        Some(runmat_types::DisplayAttributeFacts {
            is_hidden: None,
            is_abstract: None,
        }),
    ];
    for expected in attribute_cases {
        let mut code = script(None);
        let Instr::RegisterClass {
            display,
            methods,
            is_abstract,
            ..
        } = &mut code.instructions[0]
        else {
            unreachable!()
        };
        *display = expected;
        *is_abstract = expected
            .and_then(|facts| facts.is_abstract)
            .unwrap_or(false);
        methods.push(crate::bytecode::instr::BytecodeClassMethod {
            display: expected,
            name: "method".into(),
            function_name: "ClassDisplayWireFixture.method".into(),
            role: runmat_types::ClassMethodRole::Ordinary,
            is_static: false,
            is_abstract: *is_abstract,
            is_sealed: false,
            access: runmat_types::MemberAccess::Public,
        });
        let bytes = encode_interpreter_script_v2(&code).unwrap();
        if expected.is_some() {
            let mut absent = code.clone();
            let Instr::RegisterClass {
                display, methods, ..
            } = &mut absent.instructions[0]
            else {
                unreachable!()
            };
            *display = None;
            methods[0].display = None;
            assert_ne!(bytes, encode_interpreter_script_v2(&absent).unwrap());
            assert_ne!(
                crate::bytecode::program::local_bytecode_semantic_fingerprint(&code).unwrap(),
                crate::bytecode::program::local_bytecode_semantic_fingerprint(&absent).unwrap()
            );
        }
        let decoded = decode_interpreter_script_v2(&bytes).unwrap();
        let Instr::RegisterClass {
            display, methods, ..
        } = &decoded.instructions[0]
        else {
            unreachable!()
        };
        assert_eq!(*display, expected);
        assert_eq!(methods[0].display, expected);
        assert_eq!(encode_interpreter_script_v2(&decoded).unwrap(), bytes);
        let registry = FunctionRegistry::new(HashMap::from([(
            FunctionId(0),
            FunctionBytecode {
                instructions: code.instructions,
                ..Default::default()
            },
        )]));
        let bytes = encode_interpreter_program_v2(&registry).unwrap();
        let decoded = decode_interpreter_program_v2(&bytes).unwrap();
        let Instr::RegisterClass {
            display, methods, ..
        } = &decoded.functions[&FunctionId(0)].instructions[0]
        else {
            unreachable!()
        };
        assert_eq!(*display, expected);
        assert_eq!(methods[0].display, expected);
        assert_eq!(encode_interpreter_program_v2(&decoded).unwrap(), bytes);
    }
}

#[test]
fn optional_abstract_property_round_trips_and_stays_independent() {
    let script = class_script;
    // cannot acquire a concrete-property default from the current reader.
    for expected in [None, Some(false), Some(true)] {
        let mut code = script(None);
        let Instr::RegisterClass { properties, .. } = &mut code.instructions[0] else {
            unreachable!()
        };
        properties[0].is_abstract = expected;
        let bytes = encode_interpreter_script_v2(&code).unwrap();
        let decoded = decode_interpreter_script_v2(&bytes).unwrap();
        let Instr::RegisterClass { properties, .. } = &decoded.instructions[0] else {
            unreachable!()
        };
        assert_eq!(properties[0].is_abstract, expected);
        assert_eq!(encode_interpreter_script_v2(&decoded).unwrap(), bytes);
        let registry = FunctionRegistry::new(HashMap::from([(
            FunctionId(0),
            FunctionBytecode {
                instructions: code.instructions,
                ..Default::default()
            },
        )]));
        let bytes = encode_interpreter_program_v2(&registry).unwrap();
        let decoded = decode_interpreter_program_v2(&bytes).unwrap();
        let Instr::RegisterClass { properties, .. } =
            &decoded.functions[&FunctionId(0)].instructions[0]
        else {
            unreachable!()
        };
        assert_eq!(properties[0].is_abstract, expected);
        assert_eq!(encode_interpreter_program_v2(&decoded).unwrap(), bytes);
    }
}

#[test]
fn hidden_and_public_class_properties_encode_differently() {
    let public = class_script(Some(false));
    let script = class_script;
    let hidden = script(Some(true));
    let public_bytes = encode_interpreter_script_v2(&public).unwrap();
    let hidden_bytes = encode_interpreter_script_v2(&hidden).unwrap();
    assert_ne!(public_bytes, hidden_bytes);
    assert_eq!(
        visibility(&decode_interpreter_script_v2(&public_bytes).unwrap()),
        Some(false)
    );
    assert_eq!(
        visibility(&decode_interpreter_script_v2(&hidden_bytes).unwrap()),
        Some(true)
    );
    assert_ne!(
        crate::bytecode::program::local_bytecode_semantic_fingerprint(&public).unwrap(),
        crate::bytecode::program::local_bytecode_semantic_fingerprint(&hidden).unwrap(),
    );
}

#[test]
fn function_registry_artifacts_carry_class_visibility() {
    let script = class_script;
    for expected in [Some(false), Some(true), None] {
        let code = script(expected);
        let registry = FunctionRegistry::new(HashMap::from([(
            FunctionId(0),
            FunctionBytecode {
                instructions: code.instructions,
                ..FunctionBytecode::default()
            },
        )]));
        let encoded = encode_interpreter_program_v2(&registry).unwrap();
        let decoded = decode_interpreter_program_v2(&encoded).unwrap();
        let Instr::RegisterClass { properties, .. } =
            &decoded.functions[&FunctionId(0)].instructions[0]
        else {
            panic!("class instruction")
        };
        assert_eq!(properties[0].is_hidden, expected);
        assert_eq!(encode_interpreter_program_v2(&decoded).unwrap(), encoded);
    }
}
