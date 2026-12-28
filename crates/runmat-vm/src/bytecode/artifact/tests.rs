use super::envelope::decode_envelope_bounded;
use super::*;
use crate::bytecode::{
    Bytecode, FunctionRegistry, BYTECODE_SCHEMA_VERSION, FUNCTION_REGISTRY_SCHEMA_VERSION,
};
use crate::{FunctionBytecode, Instr};
use runmat_hir::FunctionId;
use std::collections::{HashMap, HashSet};

const SCRIPT_V2_PREAMBLE: &[u8] = b"runmat-interpreter-script-v2\n";
const PROGRAM_V2_PREAMBLE: &[u8] = b"runmat-interpreter-program-v2\n";

#[test]
fn staged_parent_lists_round_trip_only_under_their_exact_pair() {
    use crate::bytecode::instr::BytecodeDirectSuperclasses;
    use crate::InstructionWireRevision;

    let parents = ["ZParent".into(), "AParent".into()];
    let declaration = Instr::RegisterClass {
        display: None,
        name: "Combined".into(),
        super_class: None,
        inferior_classes: Vec::new(),
        direct_superclasses: Some(BytecodeDirectSuperclasses {
            names: parents.to_vec(),
            handle_compatible: Some(true),
        }),
        is_sealed: false,
        is_abstract: false,
        properties: Vec::new(),
        methods: Vec::new(),
        events: Vec::new(),
        enumerations: Vec::new(),
    };
    let mut script = Bytecode::with_instructions(vec![declaration.clone(), Instr::Return], 0);
    assert!(encode_interpreter_script_v2(&script).is_err());
    script.artifact_revision = InstructionWireRevision::DirectSuperclasses;
    let bytes = encode_interpreter_script_v2(&script).unwrap();
    let decoded = decode_interpreter_script_v2(&bytes).unwrap();
    assert_eq!(
        decoded.artifact_revision,
        InstructionWireRevision::DirectSuperclasses
    );
    assert_eq!(
        decoded.instructions[0].class_parents().unwrap(),
        (parents.as_slice(), Some(true))
    );
    assert_eq!(encode_interpreter_script_v2(&decoded).unwrap(), bytes);

    let mut registry = FunctionRegistry::new(HashMap::from([(
        FunctionId(1),
        FunctionBytecode {
            function: FunctionId(1),
            instructions: vec![declaration, Instr::Return],
            ..FunctionBytecode::default()
        },
    )]));
    assert_eq!(
        registry.artifact_revision,
        InstructionWireRevision::DirectSuperclasses
    );
    registry.artifact_revision = InstructionWireRevision::AutomaticStatement;
    assert!(encode_interpreter_program_v2(&registry).is_err());
    registry.artifact_revision = InstructionWireRevision::DirectSuperclasses;
    let bytes = encode_interpreter_program_v2(&registry).unwrap();
    let decoded = decode_interpreter_program_v2(&bytes).unwrap();
    assert_eq!(
        decoded.artifact_revision,
        InstructionWireRevision::DirectSuperclasses
    );
    assert_eq!(
        decoded.functions[&FunctionId(1)].instructions[0]
            .class_parents()
            .unwrap()
            .0,
        parents.as_slice()
    );
    assert_eq!(encode_interpreter_program_v2(&decoded).unwrap(), bytes);

    if let Instr::RegisterClass { super_class, .. } = &mut script.instructions[0] {
        *super_class = Some("Legacy".into());
    }
    assert!(encode_interpreter_script_v2(&script).is_err());
}

#[path = "tests/class_display.rs"]
mod class_display;
#[path = "tests/class_fixture.rs"]
mod class_fixture;
#[path = "tests/class_revisions.rs"]
mod class_revisions;
#[path = "tests/envelope_round_trips.rs"]
mod envelope_round_trips;
#[path = "tests/rejections.rs"]
mod rejections;
#[path = "tests/round_trips.rs"]
mod round_trips;

#[cfg(feature = "native-accel")]
#[path = "tests/stage.rs"]
mod stage;

#[path = "tests/incoming_workspace.rs"]
mod incoming_workspace;

#[path = "tests/map_order.rs"]
mod map_order;
