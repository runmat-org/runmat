use runmat_execution::value::{
    CharacterEncoding, DenseValue, ElementType, InlineValue, StructField,
};

use super::super::{ProgramExecutionObjectLocation, ProgramExecutionOutputs};
use super::*;

const MIB: u64 = 1024 * 1024;
const AMPLE: LargeResultBudget = LargeResultBudget {
    envelope_bytes: 16 * MIB,
    memory_bytes: 1024 * MIB,
    scratch_bytes: 1024 * MIB,
};

fn inline(value: InlineValue) -> ValuePayload {
    ValuePayload::Inline(Box::new(value))
}

/// A row of elements whose bytes don't repeat and don't compress.
fn row(element_type: ElementType, bytes: u64) -> ValuePayload {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let data = (0..bytes).map(|_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u8
    });
    inline(InlineValue::Dense(DenseValue {
        element_type,
        shape: vec![1, bytes / element_type.byte_width()],
        little_endian_data: data.collect(),
    }))
}

fn store(
    outputs: Vec<ValuePayload>,
    budget: LargeResultBudget,
) -> (ProgramExecutionResponse, Vec<ProgramExecutionObject>) {
    let mut pieces = Vec::new();
    let response = ProgramExecutionResponse::Success { outputs }
        .store_large_result("run-1", budget, &mut |piece| {
            piece.validate()?;
            pieces.push(piece);
            Ok(())
        })
        .unwrap();
    (response, pieces)
}

/// Send outputs as the main program does and read them as the sender does.
fn round_trip(outputs: Vec<ValuePayload>) -> (u16, usize) {
    let expected = ProgramExecutionResponse::Success {
        outputs: outputs.clone(),
    };
    let (response, pieces) = store(outputs, AMPLE);
    let locations = pieces
        .iter()
        .enumerate()
        .map(|(index, piece)| ProgramExecutionObjectLocation {
            reference: piece.reference.clone(),
            artifact_id: format!("artifact-{index}"),
        })
        .collect();
    let envelope = ProgramExecutionOutputs::new(response, locations).unwrap();
    let bytes = serde_json::to_vec(&envelope).unwrap();
    assert!(bytes.len() < 4 * MIB as usize, "{} bytes", bytes.len());
    let received = ProgramExecutionOutputs::decode_terminal(&bytes).unwrap();
    let version = received.schema_version;
    let count = pieces.len();
    let response = if received.response.is_large_result() {
        received.response.restore_large_result(pieces).unwrap()
    } else {
        received.response
    };
    assert!(response == expected, "the values changed on the way");
    (version, count)
}

#[test]
fn a_result_of_any_size_comes_back_unchanged() {
    // A shape counts eight bytes for each of its two dimensions.
    assert_eq!(round_trip(vec![row(ElementType::U8, MIB - 16)]), (9, 0));
    assert_eq!(round_trip(vec![row(ElementType::U8, MIB - 15)]), (10, 1));
    for bytes in [MIB - 8, MIB + 8, 8_000_000, 32_000_000] {
        let (version, pieces) = round_trip(vec![row(ElementType::F64, bytes)]);
        assert_eq!(version, 10);
        assert!(pieces as u64 >= bytes / LARGE_RESULT_PIECE_BYTES as u64);
    }
}

#[test]
fn every_class_comes_back_unchanged() {
    let large = || row(ElementType::F64, 2_000_000);
    let text = (0..1_500_000_u32).map(|index| index as u16).collect();
    for value in [
        row(ElementType::ComplexF64, 2_000_000),
        row(ElementType::F32, 2_000_000),
        row(ElementType::I32, 2_000_000),
        row(ElementType::U64, 2_000_000),
        inline(InlineValue::Char {
            encoding: CharacterEncoding::Utf16CodeUnitsV1,
            shape: vec![1, 1_500_000],
            code_units: text,
        }),
        inline(InlineValue::Cell {
            shape: vec![1, 2],
            values: vec![large(), inline(InlineValue::F64Bits(f64::NAN.to_bits()))],
        }),
        inline(InlineValue::Struct(vec![StructField {
            name: "field".into(),
            value: large(),
        }])),
    ] {
        assert_eq!(round_trip(vec![value]).0, 10);
    }
}

#[test]
fn several_outputs_come_back_in_order() {
    let small = || inline(InlineValue::F64Bits(1.5_f64.to_bits()));
    round_trip(vec![small(), row(ElementType::F64, 8_000_000), small()]);
    // Each output is small enough alone, but one envelope would hold all of them.
    let (version, _) = round_trip(vec![row(ElementType::F64, 800_000); 3]);
    assert_eq!(version, 10);
}

#[test]
fn equal_pieces_stay_apart() {
    // Compressed zeros repeat, so whole pieces have the same content.
    let zeros = inline(InlineValue::Dense(DenseValue {
        element_type: ElementType::U8,
        shape: vec![1, 40_000_000],
        little_endian_data: vec![0; 40_000_000],
    }));
    assert_eq!(round_trip(vec![zeros]).0, 10);
    let mut references = Vec::new();
    let mut writer_store = |piece: ProgramExecutionObject| {
        references.push(piece.reference.id);
        Ok(())
    };
    let mut writer = PieceWriter {
        access: access("run-1"),
        value_bytes: 1,
        scratch_bytes: u64::MAX,
        stored_bytes: 0,
        exceeded: false,
        piece: Vec::new(),
        references: Vec::new(),
        store: &mut writer_store,
    };
    writer.begin();
    writer
        .write_all(&vec![7; 2 * (LARGE_RESULT_PIECE_BYTES - HEADER_BYTES)])
        .unwrap();
    writer.finish_piece().unwrap();
    assert_eq!(references.len(), 2);
    assert_ne!(references[0], references[1]);
}

#[test]
fn a_result_beyond_the_budget_names_its_size_and_the_limit() {
    let value = || vec![row(ElementType::F64, 8_000_000)];
    let memory = LargeResultBudget {
        memory_bytes: 4_000_000,
        ..AMPLE
    };
    let scratch = LargeResultBudget {
        scratch_bytes: 5_000_000,
        ..AMPLE
    };
    for (budget, limit) in [
        (memory, "4.0 MB of memory"),
        (scratch, "5.0 MB of disk space"),
    ] {
        let (response, pieces) = store(value(), budget);
        let ProgramExecutionResponse::Failure { message } = response else {
            panic!("the result was stored beyond its budget");
        };
        assert_eq!(
            message,
            format!("The run had to store a result of 8.0 MB, which is more than the {limit} it was given, so it was ended. Return less data.")
        );
        assert!(pieces.is_empty());
    }
}

#[test]
fn a_piece_that_does_not_fit_counts_once() {
    let mut writer = PieceWriter {
        access: access("run-1"),
        value_bytes: 0,
        scratch_bytes: 1_000,
        stored_bytes: 0,
        exceeded: false,
        piece: Vec::new(),
        references: Vec::new(),
        store: &mut |_| panic!("a piece beyond the budget was stored"),
    };
    writer.begin();
    writer.write_all(&[7; 2_000]).unwrap();
    for _ in 0..2 {
        assert!(writer.finish_piece().is_err());
    }
    assert!(writer.exceeded);
    assert_eq!(writer.stored_bytes, 2_000 + HEADER_BYTES as u64);
}

#[test]
fn missing_exchanged_or_changed_pieces_are_refused() {
    let (response, pieces) = store(vec![row(ElementType::F64, 16_000_000)], AMPLE);
    assert!(pieces.len() > 1);
    let mut exchanged = pieces.clone();
    exchanged.swap(0, 1);
    let mut changed = pieces.clone();
    changed[1].bytes[100] ^= 1;
    for broken in [pieces[..1].to_vec(), exchanged, changed] {
        assert!(response.clone().restore_large_result(broken).is_err());
    }
}

#[test]
fn a_result_just_over_its_limit_shows_two_different_numbers() {
    let budget = LargeResultBudget {
        memory_bytes: 2_000_000,
        ..AMPLE
    };
    let (response, _) = store(vec![row(ElementType::U8, 2_000_000)], budget);
    let ProgramExecutionResponse::Failure { message } = response else {
        panic!("the result was stored beyond its budget");
    };
    // The shape adds 16 bytes.
    assert!(
        message.contains("a result of 2.00002 MB, which is more than the 2.00000 MB of memory"),
        "{message}"
    );
}

#[test]
fn a_cell_of_many_small_values_comes_back_unchanged() {
    let values = (0..200_000_u64).map(|index| inline(InlineValue::F64Bits(index)));
    let cell = inline(InlineValue::Cell {
        shape: vec![200, 1000],
        values: values.collect(),
    });
    // Its values are small, but there are more of them than one envelope may hold.
    assert_eq!(round_trip(vec![cell]).0, 10);
}

#[test]
fn a_text_longer_than_one_message_is_stored() {
    // Text counts against a limit of its own, which is larger than one message.
    let text = || inline(InlineValue::String("a".repeat(9_000_000).into()));
    let worker = LargeResultBudget {
        envelope_bytes: 8 * MIB,
        ..AMPLE
    };
    assert!(store(vec![text()], worker).0.is_large_result());
    assert!(!store(vec![text()], AMPLE).0.is_large_result());
}

#[test]
fn a_result_in_a_newer_form_is_recognized() {
    let envelope = |version: u16| {
        format!(r#"{{"schema_version":{version},"response":{{"unknown":1}},"new_field":2}}"#)
    };
    assert!(ProgramExecutionOutputs::is_newer_form(
        envelope(11).as_bytes()
    ));
    for bytes in [envelope(9), envelope(10), "damaged".into()] {
        assert!(!ProgramExecutionOutputs::is_newer_form(bytes.as_bytes()));
    }
}
