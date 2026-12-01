//! Canonical owned text conversion for fixed builtin parameters. Existing
//! text retains its original bytes; formatting uses bounded stack control,
//! then admits only the actual final UTF-8 allocation.
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan, HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::RuntimeError;
use runmat_value::{IntValue, Utf16CodeUnit, Utf16TextCopyError, Utf8Text, Value};
use std::fmt::Write;

pub fn convert(value: &Value, runtime: Option<&RuntimeContext>) -> Result<Utf8Text, RuntimeError> {
    convert_with(
        value,
        |text| retain(text, runtime),
        |units| copy_chars(units, runtime),
        |text| copy_str(text, runtime),
    )
}

/// Convert a scalar argument without selecting a replacement allocation owner.
pub(crate) fn convert_captured(
    value: &Value,
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
) -> Result<Utf8Text, RuntimeError> {
    convert_with(
        value,
        |text| retain_captured(text, runtime, captured),
        |units| copy_chars_captured(units, runtime, captured),
        |text| copy_parts_captured(&[text], runtime, captured),
    )
}

/// Own text for an output that may still be discarded. Share text that is
/// already admitted. Copy unclaimed input so a failed output cannot attach
/// a lasting charge to an unchanged caller value.
pub(crate) fn convert_staged_captured(
    value: &Value,
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
) -> Result<Utf8Text, RuntimeError> {
    convert_with(
        value,
        |text| {
            if captured.is_managed() && !text.has_retained_claim() {
                copy_parts_captured(&[text.as_str()], runtime, captured)
            } else {
                retain_captured(text, runtime, captured)
            }
        },
        |units| copy_chars_captured(units, runtime, captured),
        |text| copy_parts_captured(&[text], runtime, captured),
    )
}

fn convert_with(
    value: &Value,
    retain_text: impl FnOnce(&Utf8Text) -> Result<Utf8Text, RuntimeError>,
    copy_units: impl FnOnce(&[Utf16CodeUnit]) -> Result<Utf8Text, RuntimeError>,
    copy_formatted: impl FnOnce(&str) -> Result<Utf8Text, RuntimeError>,
) -> Result<Utf8Text, RuntimeError> {
    match value {
        Value::String(text) => retain_text(
            text.text_ref()
                .ok_or_else(|| invalid("cannot convert missing string to scalar text"))?,
        ),
        Value::StringArray(array) => {
            if array.data().len() == 1 {
                retain_text(
                    array.data()[0]
                        .text_ref()
                        .ok_or_else(|| invalid("cannot convert missing string to scalar text"))?,
                )
            } else {
                Err(invalid("cannot convert string array to scalar string"))
            }
        }
        Value::CharArray(array) => {
            if crate::builtins::common::shape::effective_rank(&array.shape) > 2
                || !(array.rows == 1 || (array.rows == 0 && array.cols == 0))
            {
                return Err(invalid(
                    "cannot convert multi-row char array to scalar string",
                ));
            }
            array.validate_layout().map_err(invalid)?;
            copy_units(array.data())
        }
        Value::Num(value) => formatted(value, copy_formatted),
        Value::Bool(value) => formatted(value, copy_formatted),
        Value::Int(value) => match value {
            IntValue::I8(v) => formatted(v, copy_formatted),
            IntValue::I16(v) => formatted(v, copy_formatted),
            IntValue::I32(v) => formatted(v, copy_formatted),
            IntValue::I64(v) => formatted(v, copy_formatted),
            IntValue::U8(v) => formatted(v, copy_formatted),
            IntValue::U16(v) => formatted(v, copy_formatted),
            IntValue::U32(v) => formatted(v, copy_formatted),
            IntValue::U64(v) => formatted(v, copy_formatted),
        },
        _ => Err(invalid("cannot convert argument to scalar text")),
    }
}

/// Encode an already-validated domain character sequence directly in its
/// final UTF-8 owner. Shape policy remains with the owning domain.
pub(crate) fn copy_chars(
    characters: &[Utf16CodeUnit],
    runtime: Option<&RuntimeContext>,
) -> Result<Utf8Text, RuntimeError> {
    let Some(runtime) = runtime else {
        return copy_chars_unbounded(characters);
    };
    let captured =
        CapturedHostAllocation::capture(runtime).map_err(|e| allocation(Some(runtime), e))?;
    copy_chars_captured(characters, runtime, &captured)
}

pub(crate) fn copy_chars_captured(
    characters: &[Utf16CodeUnit],
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
) -> Result<Utf8Text, RuntimeError> {
    let (length, bytes) =
        Utf8Text::requested_bytes_for_utf16_with(characters, |_| captured.check(runtime))
            .map_err(|e| utf16_copy_error(Some(runtime), e))?;
    let receipt = captured
        .admit(
            runtime,
            output_plan(Some(runtime), bytes, usize::from(length != 0))?,
        )
        .map_err(|e| allocation(Some(runtime), e))?;
    let text = if let Some(receipt) = &receipt {
        let permit = receipt
            .output_permit(runtime)
            .map_err(|e| allocation(Some(runtime), e))?;
        let text = Utf8Text::try_copy_utf16_exact_with(characters, &permit, |_| {
            receipt.checkpoint(runtime)
        });
        receipt
            .checkpoint(runtime)
            .map_err(|e| allocation(Some(runtime), e))?;
        text.map_err(|e| utf16_copy_error(Some(runtime), e))?
    } else {
        copy_chars_unbounded(characters)?
    };
    captured
        .check(runtime)
        .map_err(|e| allocation(Some(runtime), e))?;
    Ok(text)
}

fn copy_chars_unbounded(characters: &[Utf16CodeUnit]) -> Result<Utf8Text, RuntimeError> {
    runmat_value::decode_utf16_code_units(characters)
        .map(Utf8Text::new)
        .map_err(|source| {
            crate::runtime_error::semantic_error_with_source(
                "ArgumentConversion",
                "argument text contains malformed UTF-16",
                source,
            )
        })
}
fn retain(text: &Utf8Text, runtime: Option<&RuntimeContext>) -> Result<Utf8Text, RuntimeError> {
    let Some(runtime) = runtime else {
        return Ok(text.clone());
    };
    let captured = CapturedHostAllocation::capture(runtime)
        .map_err(|source| allocation(Some(runtime), source))?;
    retain_captured(text, runtime, &captured)
}

/// Keep an already-validated original text owner under the caller's captured
/// policy. Only an unclaimed allocation needs promotion.
pub(crate) fn retain_captured(
    text: &Utf8Text,
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
) -> Result<Utf8Text, RuntimeError> {
    let bytes = if text.has_retained_claim() {
        0
    } else {
        Utf8Text::requested_bytes_for_capacity(text.capacity())
            .map_err(|e| allocation(Some(runtime), e.into()))?
    };
    let receipt = captured
        .admit(
            runtime,
            output_plan(Some(runtime), bytes, usize::from(bytes != 0))?,
        )
        .map_err(|source| allocation(Some(runtime), source))?;
    if let Some(receipt) = &receipt {
        let permit = receipt
            .output_permit(runtime)
            .map_err(|e| allocation(Some(runtime), e))?;
        let text = text.clone().try_admit_exact(&permit);
        receipt
            .checkpoint(runtime)
            .map_err(|e| allocation(Some(runtime), e))?;
        text.map_err(|e| allocation(Some(runtime), e.source().into()))
    } else {
        Ok(text.clone())
    }
}
pub fn copy_str(text: &str, runtime: Option<&RuntimeContext>) -> Result<Utf8Text, RuntimeError> {
    let bytes = Utf8Text::requested_bytes_for_capacity(text.len())
        .map_err(|e| allocation(runtime, e.into()))?;
    let receipt = admit(runtime, bytes, usize::from(!text.is_empty()))?;
    if let Some(receipt) = &receipt {
        let context = runtime.expect("selected managed context");
        let permit = receipt
            .output_permit(context)
            .map_err(|e| allocation(runtime, e))?;
        let text =
            Utf8Text::try_copy_str_exact_with(text, &permit, |_| receipt.checkpoint(context));
        receipt
            .checkpoint(context)
            .map_err(|e| allocation(runtime, e))?;
        text.map_err(|e| copy_error(runtime, e))
    } else {
        Ok(text.into())
    }
}

/// Adopt a caller-owned argument's original bytes. Managed execution reserves
/// the actual capacity and shared header before constructing the text owner.
pub fn adopt_string(
    text: String,
    runtime: Option<&RuntimeContext>,
) -> Result<Utf8Text, RuntimeError> {
    let bytes = Utf8Text::requested_bytes_for_capacity(text.capacity())
        .map_err(|source| allocation(runtime, source.into()))?;
    let receipt = admit(runtime, bytes, usize::from(text.capacity() != 0))?;
    let Some(receipt) = receipt else {
        return Ok(Utf8Text::new(text));
    };
    let context = runtime.expect("managed argument text requires its context");
    let permit = receipt
        .output_permit(context)
        .map_err(|source| allocation(runtime, source))?;
    let text = Utf8Text::try_adopt_string_exact(text, &permit);
    receipt
        .checkpoint(context)
        .map_err(|source| allocation(runtime, source))?;
    text.map_err(|source| allocation(runtime, (*source.source()).into()))
}

pub fn copy_parts(
    parts: &[&str],
    runtime: Option<&RuntimeContext>,
) -> Result<Utf8Text, RuntimeError> {
    let Some(runtime) = runtime else {
        checked_parts_length(parts, None, || Ok(()))?;
        return Ok(Utf8Text::new(parts.iter().copied().collect()));
    };
    let captured =
        CapturedHostAllocation::capture(runtime).map_err(|e| allocation(Some(runtime), e))?;
    copy_parts_captured(parts, runtime, &captured)
}

pub(crate) fn copy_parts_captured(
    parts: &[&str],
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
) -> Result<Utf8Text, RuntimeError> {
    let check = || {
        captured
            .check(runtime)
            .map_err(|e| allocation(Some(runtime), e))
    };
    let length = checked_parts_length(parts, Some(runtime), check)?;
    let bytes = Utf8Text::requested_bytes_for_capacity(length)
        .map_err(|e| allocation(Some(runtime), e.into()))?;
    let receipt = captured
        .admit(
            runtime,
            output_plan(Some(runtime), bytes, usize::from(length != 0))?,
        )
        .map_err(|e| allocation(Some(runtime), e))?;
    let text = if let Some(receipt) = &receipt {
        let permit = receipt
            .output_permit(runtime)
            .map_err(|e| allocation(Some(runtime), e))?;
        let result =
            Utf8Text::try_copy_parts_exact_with(parts, &permit, |_| receipt.checkpoint(runtime));
        receipt
            .checkpoint(runtime)
            .map_err(|e| allocation(Some(runtime), e))?;
        result.map_err(|e| copy_error(Some(runtime), e))?
    } else {
        Utf8Text::new(parts.iter().copied().collect())
    };
    check()?;
    Ok(text)
}

fn checked_parts_length(
    parts: &[&str],
    runtime: Option<&RuntimeContext>,
    check: impl Fn() -> Result<(), RuntimeError>,
) -> Result<usize, RuntimeError> {
    parts.iter().try_fold(0usize, |length, part| {
        check()?;
        length
            .checked_add(part.len())
            .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))
    })
}

// Rust Display's fixed scalar formats fit this control buffer, including a
// signed smallest f64 subnormal in non-exponent notation. Overflow is checked
// rather than silently truncating or falling back to an allocating String.
struct ScalarText {
    bytes: [u8; 512],
    len: usize,
}
impl std::fmt::Write for ScalarText {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let end = self
            .len
            .checked_add(text.len())
            .filter(|&n| n <= self.bytes.len())
            .ok_or(std::fmt::Error)?;
        self.bytes[self.len..end].copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}
fn formatted(
    value: &impl std::fmt::Display,
    copy: impl FnOnce(&str) -> Result<Utf8Text, RuntimeError>,
) -> Result<Utf8Text, RuntimeError> {
    let mut output = ScalarText {
        bytes: [0; 512],
        len: 0,
    };
    write!(&mut output, "{value}")
        .map_err(|_| invalid("scalar text conversion exceeds its bounded formatter"))?;
    let text =
        std::str::from_utf8(&output.bytes[..output.len]).expect("formatter writes UTF-8 strings");
    copy(text)
}
fn admit(
    runtime: Option<&RuntimeContext>,
    bytes: usize,
    claims: usize,
) -> Result<Option<HostAllocationReceipt>, RuntimeError> {
    HostAllocationReceipt::admit(runtime, output_plan(runtime, bytes, claims)?)
        .map_err(|e| allocation(runtime, e))
}
fn output_plan(
    runtime: Option<&RuntimeContext>,
    bytes: usize,
    claims: usize,
) -> Result<HostAllocationPlan, RuntimeError> {
    let output = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(bytes).map_err(|_| allocation(runtime, HostAllocationError::Overflow))?,
        claims,
    )
    .map_err(|e| allocation(runtime, e))?;
    HostAllocationPlan::new(0, output).map_err(|e| allocation(runtime, e))
}
fn copy_error(
    runtime: Option<&RuntimeContext>,
    source: runmat_value::ExactArrayInitializationError<HostAllocationError>,
) -> RuntimeError {
    match source {
        runmat_value::ExactArrayInitializationError::Allocation(e) => allocation(runtime, e.into()),
        runmat_value::ExactArrayInitializationError::Element(e) => allocation(runtime, e),
    }
}
fn utf16_copy_error(
    runtime: Option<&RuntimeContext>,
    source: runmat_value::ExactArrayInitializationError<Utf16TextCopyError<HostAllocationError>>,
) -> RuntimeError {
    match source {
        runmat_value::ExactArrayInitializationError::Allocation(error) => {
            allocation(runtime, error.into())
        }
        runmat_value::ExactArrayInitializationError::Element(Utf16TextCopyError::Checkpoint(
            error,
        )) => allocation(runtime, error),
        runmat_value::ExactArrayInitializationError::Element(Utf16TextCopyError::Decode(
            source,
        )) => crate::runtime_error::semantic_error_with_source(
            "ArgumentConversion",
            "argument text contains malformed UTF-16",
            source,
        ),
    }
}
fn invalid(message: impl Into<String>) -> RuntimeError {
    crate::runtime_error::semantic_error("ArgumentConversion", message)
}
fn allocation(runtime: Option<&RuntimeContext>, source: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:Call:Text",
        "argument text conversion failed",
        source,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::host_effect::ManagedHostEffectLedger;
    use crate::context::{
        ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use std::{cell::Cell, rc::Rc};

    struct RotatingTextOwner {
        original: ManagedHostEffectLedger,
        replacement: ManagedHostEffectLedger,
        reads: Cell<usize>,
        switch_after: usize,
        initially_unbounded: bool,
    }

    impl RuntimeParallelService for RotatingTextOwner {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let reads = self.reads.get();
            let replaced = reads >= self.switch_after;
            let state = if replaced {
                &self.replacement
            } else {
                &self.original
            }
            .snapshot();
            self.reads.set(reads + 1);
            RuntimeParallelResources {
                memory_available_bytes: (!self.initially_unbounded || replaced)
                    .then_some(state.free_bytes()),
                epoch: state.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(if self.reads.get() >= self.switch_after {
                self.replacement.clone()
            } else {
                self.original.clone()
            })
        }
    }

    fn text_context(owner: Rc<RotatingTextOwner>) -> RuntimeContext {
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(RuntimeServicePorts::default().with_parallel(owner))
    }

    #[test]
    fn concatenation_never_reacquires_a_replacement_allocation_owner() {
        for (switch_after, initially_unbounded) in [(4, false), (1, true)] {
            let owner = Rc::new(RotatingTextOwner {
                original: ManagedHostEffectLedger::new(16_384),
                replacement: ManagedHostEffectLedger::new(16_384),
                reads: Cell::new(0),
                // Replace during acquisition/preflight, before anything is
                // admitted. Both ledgers stay current at the same epoch.
                switch_after,
                initially_unbounded,
            });
            let runtime = text_context(owner.clone());
            let error = copy_parts(&["a", "b"], Some(&runtime)).unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:parallel:InfrastructureFailure")
            );
            for ledger in [&owner.original, &owner.replacement] {
                let state = ledger.snapshot();
                assert_eq!(state.live_reserved_bytes, 0);
                assert_eq!(state.live_claimed_bytes, 0);
                assert_eq!(state.peak_reserved_bytes, 0);
            }
        }
    }

    #[test]
    fn concatenation_retains_only_its_explicit_owner_under_a_foreign_context() {
        let owner = Rc::new(RotatingTextOwner {
            original: ManagedHostEffectLedger::new(16_384),
            replacement: ManagedHostEffectLedger::new(16_384),
            reads: Cell::new(0),
            switch_after: usize::MAX,
            initially_unbounded: false,
        });
        let foreign = Rc::new(RotatingTextOwner {
            original: ManagedHostEffectLedger::new(16_384),
            replacement: ManagedHostEffectLedger::new(16_384),
            reads: Cell::new(0),
            switch_after: usize::MAX,
            initially_unbounded: false,
        });
        let runtime = text_context(owner.clone());
        let foreign_runtime = text_context(foreign.clone());
        let _entered = foreign_runtime.enter();
        let result = copy_parts(&["é", "🙂"], Some(&runtime)).unwrap();
        assert_eq!(result.as_str(), "é🙂");
        let expected = HostAllocationPlan::retained_exact_output_bytes(
            Utf8Text::requested_bytes_for_capacity("é🙂".len()).unwrap() as u64,
            1,
        )
        .unwrap();
        assert_eq!(owner.original.snapshot().live_claimed_bytes, expected);
        assert_eq!(foreign.original.snapshot().live_reserved_bytes, 0);
        let alias = result.clone();
        drop(result);
        assert_eq!(owner.original.snapshot().live_claimed_bytes, expected);
        drop(alias);
        assert_eq!(owner.original.snapshot().live_claimed_bytes, 0);
        assert_eq!(owner.original.snapshot().live_reserved_bytes, 0);
    }

    #[test]
    fn bounded_scalar_formatter_preserves_existing_conversion() {
        for value in [
            Value::Num(f64::from_bits(1)),
            Value::Num(-f64::from_bits(1)),
            Value::Num(f64::MAX),
            Value::Num(-0.0),
            Value::Num(f64::INFINITY),
            Value::Num(f64::NAN),
            Value::Bool(true),
            Value::Int(IntValue::I64(i64::MIN)),
            Value::Int(IntValue::U64(u64::MAX)),
        ] {
            let expected = String::try_from(&value).expect("existing scalar text conversion");
            assert_eq!(convert(&value, None).unwrap().as_str(), expected);
        }
    }

    #[test]
    fn original_text_is_retained_and_unicode_characters_are_encoded() {
        let mut original = String::with_capacity(43);
        original.push_str("member");
        let pointer = original.as_ptr();
        let adopted = adopt_string(original, None).unwrap();
        assert_eq!(adopted.as_str(), "member");
        assert_eq!(adopted.as_str().as_ptr(), pointer);
        let text = Utf8Text::new("a🙂é".to_owned());
        let pointer = text.as_str().as_ptr();
        let retained = convert(&Value::String(text.into()), None).unwrap();
        assert_eq!(retained.as_str().as_ptr(), pointer);
        let characters =
            runmat_value::CharArray::from_unicode_scalars(vec!['a', '🙂', 'é'], 1, 4).unwrap();
        assert_eq!(characters.shape(), &[1, 4]);
        assert_eq!(
            convert(&Value::CharArray(characters), None)
                .unwrap()
                .as_str(),
            "a🙂é"
        );
        let column = runmat_value::CharArray::from_unicode_scalars(vec!['a', 'b'], 2, 1).unwrap();
        assert!(convert(&Value::CharArray(column), None).is_err());
        assert_eq!(
            copy_parts(&["a🙂", "", "é"], None).unwrap().as_str(),
            "a🙂é"
        );
        let malformed = runmat_value::CharArray::from_code_units(
            vec![runmat_value::Utf16CodeUnit::from_raw(0xD83D)],
            1,
            1,
        )
        .unwrap();
        let error = convert(&Value::CharArray(malformed), None).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:ArgumentConversion"));
        assert!(std::error::Error::source(&error)
            .and_then(|source| source.downcast_ref::<runmat_value::Utf16DecodeError>())
            .is_some());
    }
}
