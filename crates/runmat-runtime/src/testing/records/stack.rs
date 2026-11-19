//! Publish available test source frames using the standard stack columns.

use runmat_test::descriptor::SourceDescriptor;
use runmat_value::{SharedShape, Value};

use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValues};
use crate::runtime_error::RuntimeErrorOwner;
use crate::BuiltinResult;

#[derive(Clone, Copy)]
struct Frame<'a> {
    file: &'a str,
    name: &'a str,
    line: Option<u64>,
}

pub(super) fn from_source(
    runtime: &RuntimeContext,
    source: Option<&SourceDescriptor>,
) -> BuiltinResult<RootedValue> {
    let frame = source.map(|source| Frame {
        file: &source.relative_path,
        name: &source.semantic_path,
        line: (source.span.start_line != 0).then_some(u64::from(source.span.start_line)),
    });
    stack(runtime, usize::from(frame.is_some()), |_| {
        frame.expect("one source frame")
    })
}

pub(super) fn from_exception(
    runtime: &RuntimeContext,
    original: Option<&RuntimeErrorOwner>,
) -> BuiltinResult<RootedValue> {
    let frames = original.map_or(&[][..], |error| error.context.call_frames.as_slice());
    stack(runtime, frames.len(), |index| {
        let frame = &frames[index];
        let source = frame.diagnostic_source.as_ref();
        Frame {
            file: source.map_or("", |source| source.display_name()),
            name: &frame.function,
            line: source
                .and_then(|source| source.line_column(frame.span))
                .map(|(line, _)| line),
        }
    })
}

fn stack<'a>(
    runtime: &RuntimeContext,
    count: usize,
    frame: impl Fn(usize) -> Frame<'a>,
) -> BuiltinResult<RootedValue> {
    let line_value = |frame: Frame<'_>| Value::Num(frame.line.map_or(f64::NAN, |line| line as f64));
    if count == 1 {
        let frame = frame(0);
        let file = super::char_value(runtime, frame.file)?;
        let name = super::char_value(runtime, frame.name)?;
        let line = line_value(frame);
        return crate::execution::construct_struct_from_fields_in_context(
            runtime,
            [
                ("file", file.value()),
                ("name", name.value()),
                ("line", &line),
            ]
            .into_iter(),
        );
    }
    let names = RootedValues::try_initialize_in_context(count, runtime, |index| {
        super::char_value(runtime, frame(index).name)
    })?;
    let files = RootedValues::try_initialize_in_context(count, runtime, |index| {
        super::char_value(runtime, frame(index).file)
    })?;
    let lines =
        RootedValues::try_initialize_in_context(count, runtime, |index| -> BuiltinResult<Value> {
            Ok(line_value(frame(index)))
        })?;
    crate::execution::structure::construct_struct_array_from_values_in_context(
        runtime,
        [
            ("file", &files[..]),
            ("name", &names[..]),
            ("line", &lines[..]),
        ]
        .into_iter(),
        &SharedShape::new_unmanaged(vec![count, 1]),
    )
}
