//! Formatted input shares the string scanner and the file-owned text decoder.
use super::{cooperation::FileCooperation, encoding::EncodedInputStep, registry};
use crate::builtins::strings::core::compat::{
    scalar_text,
    scan::{scan_size_from_value, sscanf_scan, SscanfResult},
};
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::Value;
use std::io::{Seek, SeekFrom};

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("fscanf: {detail}"))
        .with_builtin("fscanf")
        .with_identifier("RunMat:fscanf:InvalidInput")
        .build()
}

#[runtime_builtin(
    name = "fscanf",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::filetext::fscanf"
)]
async fn fscanf_builtin(
    runtime: Option<RuntimeContext>,
    fid: Value,
    format: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let requested = crate::output_count::current_output_count();
    if rest.len() > 1 || requested.is_some_and(|n| n > 2) {
        return Err(invalid(
            "expected two or three inputs and at most two outputs",
        ));
    }
    let fid = i32::try_from(
        super::fseek::integer(&fid).map_err(|_| invalid("expected an integer file identifier"))?,
    )
    .map_err(|_| invalid("invalid file identifier"))?;
    let format = scalar_text(&format, "fscanf")?;
    let size = rest
        .get(0)
        .map(scan_size_from_value)
        .transpose()
        .map_err(|_| invalid("invalid output size"))?;
    let result = scan(runtime.as_ref(), fid, &format, size).await?;
    Ok(match requested {
        Some(0) => Value::output_list(Vec::new()),
        Some(2) => Value::output_list(vec![result.value, Value::Num(result.count as f64)]),
        _ => result.value,
    })
}

async fn next(
    file: &mut registry::FileOperation,
    work: &mut FileCooperation,
) -> BuiltinResult<Option<u16>> {
    loop {
        match file.encoded_input_step() {
            Ok(EncodedInputStep::End) => return Ok(None),
            Ok(EncodedInputStep::Progress { bytes }) => work.completed(bytes).await?,
            Ok(EncodedInputStep::Unit { unit, bytes }) => {
                work.completed(bytes).await?;
                return Ok(Some(unit.raw()));
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => work.completed(1).await?,
            Err(e) => return Err(invalid(e)),
        }
    }
}

pub(super) async fn scan(
    runtime: Option<&RuntimeContext>,
    fid: i32,
    format: &str,
    size: Option<Vec<usize>>,
) -> BuiltinResult<SscanfResult> {
    let mut work = FileCooperation::new(runtime, "fscanf");
    let mut file =
        registry::acquire_file_in(fid, runtime).map_err(|_| invalid("invalid file identifier"))?;
    if !file.info.access.read {
        return Err(invalid("file is not open for reading"));
    }
    let start = file.stream_position().map_err(invalid)?;
    let parse = |s: &str| {
        sscanf_scan(s, format, size.clone()).map_err(|_| invalid("invalid format or size"))
    };
    let empty = parse("")?;
    if size.as_ref().is_some_and(|dims| dims.contains(&0)) {
        return Ok(empty);
    }
    file.restore_cursor_on_drop(start);
    file.prepare_encoded_input(runtime, "fscanf")?;
    let mut units = Vec::new();
    let mut eof = false;
    let mut window = 256;
    let result = loop {
        while units.len() < window || units.last().is_some_and(|u| matches!(*u, 0xd800..=0xdbff)) {
            match next(&mut file, &mut work).await? {
                Some(u) => units.push(u),
                None => {
                    eof = true;
                    break;
                }
            }
        }
        let text = String::from_utf16(&units).map_err(|_| invalid("incomplete character"))?;
        let result = parse(&text)?;
        // A numeric token, literal or exponent can straddle a read boundary.
        // Only commit an early stop when the conversion limit has been met
        // and there is a complete following separator.
        let consumed = result.next_index - 1;
        let full = size.as_ref().is_some_and(|dims| {
            dims.iter()
                .try_fold(1usize, |acc, &n| acc.checked_mul(n))
                .is_some_and(|n| result.count >= n)
        });
        if eof
            || (full
                && units
                    .get(consumed)
                    .is_some_and(|u| matches!(*u, 9 | 10 | 13 | 32)))
        {
            break result;
        }
        window = window
            .checked_mul(2)
            .ok_or_else(|| invalid("input too large"))?;
    };
    file.check_authority(runtime).map_err(invalid)?;
    let consumed = result.next_index - 1;
    if consumed < units.len() {
        // Advance in decoded units, not UTF-8 bytes. A byte seek alone loses
        // the pending low surrogate or shift state of a multibyte decoder.
        file.seek(SeekFrom::Start(start)).map_err(invalid)?;
        file.prepare_encoded_input(runtime, "fscanf")?;
        for expected in &units[..consumed] {
            if next(&mut file, &mut work).await? != Some(*expected) {
                return Err(invalid("file changed while scanning"));
            }
        }
    }
    file.check_authority(runtime).map_err(invalid)?;
    file.commit_cursor();
    if eof && consumed == units.len() {
        registry::mark_eof_encountered_in(fid, runtime);
    }
    Ok(result)
}
