use super::super::envelope;
use super::*;

pub(super) fn class_script(hidden: Option<bool>) -> Bytecode {
    Bytecode::with_instructions(
        vec![
            Instr::RegisterClass {
                display: None,
                name: "ClassDisplayWireFixture".into(),
                super_class: None,
                inferior_classes: Vec::new(),
                direct_superclasses: None,
                is_sealed: false,
                is_abstract: false,
                properties: vec![crate::bytecode::instr::BytecodeClassProperty {
                    events: Default::default(),
                    is_transient: false,
                    name: "Value".into(),
                    is_hidden: hidden,
                    is_abstract: None,
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    default_literal: None,
                    get_access: runmat_types::MemberAccess::Public,
                    set_access: runmat_types::MemberAccess::Public,
                }],
                methods: vec![],
                events: vec![],
                enumerations: vec![],
            },
            Instr::Return,
        ],
        0,
    )
}

pub(super) fn visibility(code: &Bytecode) -> Option<bool> {
    match &code.instructions[0] {
        Instr::RegisterClass { properties, .. } => properties[0].is_hidden,
        _ => panic!("class instruction"),
    }
}

pub(super) fn earlier_fixture() -> (Bytecode, serde_json::Value, Vec<u8>) {
    let earlier = class_script(None);
    let earlier_value = serde_json::to_value(&earlier).unwrap();
    let earlier_bytes = envelope::encode_payload(
        InterpreterPayloadForm::ScriptV2,
        SCRIPT_V2_PREAMBLE,
        &[("bytecode", 27)],
        &earlier_value,
    )
    .unwrap();
    (earlier, earlier_value, earlier_bytes)
}
