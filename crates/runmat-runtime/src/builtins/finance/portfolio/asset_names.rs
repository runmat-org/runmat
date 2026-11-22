//! Asset identifiers retain authored character bytes or project strings to
//! canonical MATLAB character rows. Known asset dimensions govern the list.

use super::{allocation, invalid, is_empty, is_text, BuiltinResult, RootedValue, Value, Work};
#[cfg(test)]
use super::{
    asset_count, authored_fields, has_asset_contents, publish_authored_fields,
    FunctionArgumentView, Property, RootedValueLease, RuntimeContext,
};
use crate::builtins::strings::common::{transform_character_case, TextCase};
use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use runmat_value::{
    CellArray, CharArray, ExactArrayStorage, ExactArrayStorageBuilder, SharedShape, StringElement,
    Utf16CodeUnit,
};
use std::fmt::{self, Write};

pub(super) enum Names<'a> {
    Cell(&'a CellArray),
    Strings(&'a [StringElement]),
    #[cfg(test)]
    Explicit(FunctionArgumentView<'a>),
    #[cfg(test)]
    Defaults,
}

#[derive(Clone, Copy)]
enum Label<'a> {
    Char(&'a CharArray),
    Text(&'a str),
}

impl<'a> Label<'a> {
    fn read(value: &'a Value) -> BuiltinResult<Self> {
        if !is_text(value) {
            return Err(invalid(
                "asset names must be character rows or nonmissing scalar strings",
            ));
        }
        match value {
            Value::CharArray(chars) => Ok(Self::Char(chars)),
            Value::String(name) => Ok(Self::Text(name.as_str().expect("admitted scalar string"))),
            Value::StringArray(names) => Ok(Self::Text(
                names.data()[0].as_str().expect("admitted scalar string"),
            )),
            _ => unreachable!("admitted text"),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Style<'a> {
    prefix: Label<'a>,
    uppercase: bool,
}

impl<'a> Style<'a> {
    pub(super) fn admit(
        prefix: &'a Value,
        uppercase: &Value,
        apply_case: bool,
    ) -> BuiltinResult<Self> {
        let prefix = Label::read(prefix)
            .map_err(|_| invalid("defaultforAssetList must be a character row or scalar string"))?;
        let uppercase = match uppercase {
            Value::Bool(flag) => *flag,
            Value::LogicalArray(array)
                if array.shape.as_slice() == [1, 1] && array.data.len() == 1 =>
            {
                array.data[0] != 0
            }
            _ => return Err(invalid("uppercaseAssetList must be a logical scalar")),
        };
        Ok(Self {
            prefix,
            uppercase: uppercase && apply_case,
        })
    }

    async fn numbered(self, index: usize, work: &mut Work<'_>) -> BuiltinResult<Value> {
        let mut digits = ShortText::new();
        write!(&mut digits, "{}", index + 1)
            .map_err(|_| invalid("default asset identifier is too long"))?;
        let suffix = || digits.as_str().encode_utf16().map(Utf16CodeUnit::from_raw);
        match self.prefix {
            Label::Char(prefix) => {
                utf16_row(prefix.data().iter().copied().chain(suffix()), work).await
            }
            Label::Text(prefix) => {
                utf16_row(
                    prefix
                        .encode_utf16()
                        .map(Utf16CodeUnit::from_raw)
                        .chain(suffix()),
                    work,
                )
                .await
            }
        }
    }
}

pub(super) async fn default_prefix(work: &mut Work<'_>) -> BuiltinResult<Value> {
    char_row("Asset", work).await
}

#[cfg(test)]
const METHOD: &str = "setAssetList";

/// Value-semantic method body shared by eventual function and dot dispatch.
/// The method is a label edit: it neither permutes nor subsets assets.
#[cfg(test)]
pub(super) async fn set_asset_list(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let mut work = Work::capture_for(runtime, METHOD)?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    let Some((source @ Value::Object(object), supplied)) = args.split_first() else {
        return Err(invalid(
            "setAssetList requires an authored Portfolio receiver",
        ));
    };
    let mut fields = authored_fields(object)?;
    let count_source = fields[Property::NumAssets as usize].expect("authored asset count");
    let count = asset_count(count_source)?;
    if count.is_none() && has_asset_contents(&fields) {
        return Err(invalid(
            "setAssetList requires NumAssets for an existing asset universe",
        ));
    }
    let source_list = fields[Property::AssetList as usize].expect("authored names");
    let names = if supplied.is_empty() {
        if !is_empty(source_list) {
            // Omitting the list on an already named portfolio is a no-op,
            // even if the hidden controls have since changed.
            work.check()?;
            return RootedValue::in_captured_context(source.clone(), runtime, &work.captured);
        }
        Some(Names::Defaults)
    } else {
        Names::from_method_args(supplied, &mut work).await?
    };
    let new_count = count.or_else(|| names.as_ref().map(|names| names.len().max(1)));
    let list = match names.as_ref() {
        Some(names) => {
            let style = Style::admit(
                fields[Property::DefaultForAssetList as usize].expect("authored prefix"),
                fields[Property::UppercaseAssetList as usize].expect("authored case"),
                true,
            )?;
            names
                .project(
                    new_count.expect("name update has a dimension"),
                    style,
                    &mut work,
                )
                .await?
        }
        None => {
            let empty = work
                .tensor([0, 0], |_| unreachable!("empty asset list"))
                .await?;
            RootedValue::in_captured_context(empty, runtime, &work.captured)?
        }
    };
    let inferred = new_count
        .filter(|_| count.is_none())
        .map(|count| Value::Num(count as f64));
    if let Some(inferred) = &inferred {
        fields[Property::NumAssets as usize] = Some(inferred);
    }
    fields[Property::AssetList as usize] = Some(list.value());
    let result = publish_authored_fields(&work, object, fields)?;
    if let (Some(names), Some(count)) = (names, new_count) {
        names.warn_about_size(count, &work, METHOD)?;
    }
    work.check()?;
    Ok(result)
}

impl<'a> Names<'a> {
    pub(super) async fn admit(
        value: Option<&'a Value>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Self>> {
        let Some(value) = value.filter(|value| !is_empty(value)) else {
            return Ok(None);
        };
        let result = match value {
            Value::Cell(cell) => {
                cell.validate_layout()
                    .map_err(|_| invalid("invalid AssetList cell layout"))?;
                if cell.data().is_empty() {
                    return Ok(None);
                }
                vector(&cell.shape)?;
                for chunk in cell.data().chunks(Work::CHUNK) {
                    for value in chunk {
                        let Value::CharArray(name) = value else {
                            return Err(invalid("AssetList cells must contain character vectors"));
                        };
                        if name.shape.len() != 2
                            || name.rows != 1
                            || name.validate_layout().is_err()
                        {
                            return Err(invalid("AssetList cells must contain character rows"));
                        }
                    }
                    work.completed(chunk.len()).await?;
                }
                Self::Cell(cell)
            }
            Value::String(name) => Self::Strings(std::slice::from_ref(name)),
            Value::StringArray(names) => {
                names
                    .validate_layout()
                    .map_err(|_| invalid("invalid AssetList string layout"))?;
                if names.data().is_empty() {
                    return Ok(None);
                }
                vector(names.shape())?;
                Self::Strings(names.data())
            }
            _ => {
                return Err(invalid(
                    "AssetList needs a cell of character vectors or a string vector",
                ))
            }
        };
        if let Self::Strings(names) = &result {
            for chunk in names.chunks(Work::CHUNK) {
                if chunk.iter().any(|name| name.as_str().is_none()) {
                    return Err(invalid(
                        "AssetList cannot contain missing string identifiers",
                    ));
                }
                work.completed(chunk.len()).await?;
            }
        }
        Ok(Some(result))
    }

    #[cfg(test)]
    async fn from_method_args(
        args: FunctionArgumentView<'a>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Self>> {
        if args.len() == 1 {
            let first = args.first().expect("one method argument");
            if let Value::Cell(cell) = first {
                cell.validate_layout()
                    .map_err(|_| invalid("invalid AssetList cell layout"))?;
                if cell.data().len() == 1 && is_empty(&cell.data()[0]) {
                    return Ok(None);
                }
            }
            if !matches!(first, Value::CharArray(_)) {
                return Self::admit(Some(first), work).await;
            }
        }
        for (index, value) in args.iter().enumerate() {
            Label::read(value)?;
            if index % Work::CHUNK == Work::CHUNK - 1 {
                work.completed(Work::CHUNK).await?;
            }
        }
        work.completed(args.len() % Work::CHUNK).await?;
        Ok(Some(Self::Explicit(args)))
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Cell(cell) => cell.data().len(),
            Self::Strings(strings) => strings.len(),
            #[cfg(test)]
            Self::Explicit(values) => values.len(),
            #[cfg(test)]
            Self::Defaults => 0,
        }
    }

    pub(super) async fn project(
        &self,
        count: usize,
        style: Style<'_>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<RootedValue> {
        // The original input batch supplies source roots, and character
        // rows do not contain GC handles. An already canonical row can share
        // all of its original backing when copying an authored Portfolio.
        if let Self::Cell(cell) = self {
            if !style.uppercase && cell.shape.as_slice() == [1, count] {
                return RootedValue::in_captured_context(
                    Value::Cell((**cell).clone()),
                    work.runtime,
                    &work.captured,
                );
            }
        }
        let mut output = Output::begin([1, count], work)?;
        let supplied = self.len();
        for at in 0..count {
            let mut value = if at < supplied {
                match self {
                    Self::Cell(cell) => cell.data()[at].clone(),
                    Self::Strings(strings) => {
                        char_row(strings[at].as_str().expect("admitted identifier"), work).await?
                    }
                    #[cfg(test)]
                    Self::Explicit(values) => match Label::read(&values[at])? {
                        Label::Char(chars) => Value::CharArray(chars.clone()),
                        Label::Text(text) => char_row(text, work).await?,
                    },
                    #[cfg(test)]
                    Self::Defaults => unreachable!("default list retains no authored label"),
                }
            } else {
                style.numbered(at, work).await?
            };
            if style.uppercase {
                let Value::CharArray(chars) = value else {
                    unreachable!("projected character row")
                };
                work.check()?;
                let units = chars.data().len();
                let chars = transform_character_case(
                    Some(work.runtime),
                    chars,
                    TextCase::Upper,
                    allocation,
                    |_| invalid("could not uppercase an asset identifier"),
                )?;
                work.completed(units).await?;
                value = Value::CharArray(chars);
            }
            output.push(value)?;
            if at % Work::CHUNK == Work::CHUNK - 1 {
                work.completed(Work::CHUNK).await?;
            }
        }
        work.completed(count % Work::CHUNK).await?;
        let (data, shape) = output.finish(work)?;
        let cell = if data.is_exact() && shape.is_admitted() {
            CellArray::from_admitted(data, shape)
        } else {
            CellArray::from_shared_storage(data, shape)
        }
        .map_err(|_| invalid("invalid AssetList output geometry"))?;
        RootedValue::in_captured_context(Value::Cell(cell), work.runtime, &work.captured)
    }

    pub(super) fn warn_about_size(
        &self,
        count: usize,
        work: &Work<'_>,
        builtin: &'static str,
    ) -> BuiltinResult<()> {
        let supplied = self.len();
        if count == supplied || matches!(self, Self::Defaults) {
            return Ok(());
        }
        let mut text = ShortText::new();
        if count > supplied {
            write!(
                &mut text,
                "AssetList has {} too few identifiers; padded with numbered assets",
                count - supplied
            )
        } else {
            write!(
                &mut text,
                "AssetList has {} too many identifiers; using the first {count}",
                supplied - count
            )
        }
        .map_err(|_| invalid("asset warning exceeds its fixed text buffer"))?;
        work.check()?;
        let _scope = work.runtime.enter();
        crate::warnings::emit(crate::warnings::WarningRequest {
            builtin,
            identifier: "RunMat:Portfolio:AssetListLength",
            message: text.as_str(),
            show_identifier: true,
        })
    }
}

fn vector(shape: &[usize]) -> BuiltinResult<()> {
    if matches!(shape, [1, _] | [_, 1]) {
        Ok(())
    } else {
        Err(invalid("AssetList must be a row or column vector"))
    }
}

async fn char_row(text: &str, work: &mut Work<'_>) -> BuiltinResult<Value> {
    utf16_row(text.encode_utf16().map(Utf16CodeUnit::from_raw), work).await
}

async fn utf16_row(
    units: impl Iterator<Item = Utf16CodeUnit> + Clone,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    let mut len = 0usize;
    for _ in units.clone() {
        len = len
            .checked_add(1)
            .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
        if len % Work::CHUNK == 0 {
            work.completed(Work::CHUNK).await?;
        }
    }
    work.completed(len % Work::CHUNK).await?;
    let mut output = Output::begin([1, len], work)?;
    for (index, unit) in units.enumerate() {
        output.push(unit)?;
        if index % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
        }
    }
    work.completed(len % Work::CHUNK).await?;
    let (data, shape) = output.finish(work)?;
    if data.is_exact() && shape.is_admitted() {
        CharArray::from_admitted(data, shape)
    } else {
        CharArray::from_shared_storage(data, shape)
    }
    .map(Value::CharArray)
    .map_err(|_| invalid("invalid asset character output geometry"))
}

// One selected exact final backing for either character or Cell slots. No
// flattening buffers, and no allocating labels beyond a truncated list.
struct Output<T> {
    shape: SharedShape,
    slots: Slots<T>,
    receipt: Option<HostAllocationReceipt>,
}

enum Slots<T> {
    Managed(ExactArrayStorageBuilder<T>),
    Unbounded(Vec<T>),
}

impl<T> Output<T> {
    fn begin(shape: [usize; 2], work: &Work<'_>) -> BuiltinResult<Self> {
        work.check()?;
        let error = |source| allocation(work.runtime, source);
        let count = shape[0]
            .checked_mul(shape[1])
            .ok_or_else(|| error(HostAllocationError::Overflow))?;
        let shape_bytes =
            SharedShape::requested_bytes_for_rank(2).map_err(|source| error(source.into()))?;
        let data_bytes = ExactArrayStorage::<T>::requested_bytes(count)
            .map_err(|source| error(source.into()))?;
        let bytes = shape_bytes
            .checked_add(data_bytes)
            .ok_or_else(|| error(HostAllocationError::Overflow))?;
        let bytes = u64::try_from(bytes).map_err(|_| error(HostAllocationError::Overflow))?;
        let retained =
            HostAllocationPlan::retained_exact_output_bytes(bytes, 1 + usize::from(count != 0))
                .map_err(error)?;
        let plan = HostAllocationPlan::new(0, retained).map_err(error)?;
        let receipt = work.captured.admit(work.runtime, plan).map_err(error)?;
        let (shape, slots) = match &receipt {
            Some(receipt) => {
                let permit = receipt.output_permit(work.runtime).map_err(error)?;
                let shape = SharedShape::new_admitted_from_slice(&shape, &permit)
                    .map_err(|source| error(source.into()))?;
                let slots = ExactArrayStorage::<T>::try_begin(count, &permit)
                    .map_err(|source| error(source.into()))?;
                (shape, Slots::Managed(slots))
            }
            None => {
                let slots = runmat_value::exact_capacity_vec(count)
                    .map_err(|source| error(source.into()))?;
                (
                    SharedShape::new_unmanaged(shape.to_vec()),
                    Slots::Unbounded(slots),
                )
            }
        };
        work.check()?;
        Ok(Self {
            shape,
            slots,
            receipt,
        })
    }

    fn push(&mut self, value: T) -> BuiltinResult<()> {
        match &mut self.slots {
            Slots::Managed(slots) => slots
                .try_push(value)
                .map_err(|_| invalid("asset output exceeded its admitted slots")),
            Slots::Unbounded(slots) if slots.len() < slots.capacity() => {
                slots.push(value);
                Ok(())
            }
            Slots::Unbounded(_) => Err(invalid("asset output exceeded its physical slots")),
        }
    }

    fn finish(self, work: &Work<'_>) -> BuiltinResult<(ExactArrayStorage<T>, SharedShape)> {
        work.check()?;
        if let Some(receipt) = &self.receipt {
            receipt
                .checkpoint(work.runtime)
                .map_err(|source| allocation(work.runtime, source))?;
        }
        let slots = match self.slots {
            Slots::Managed(slots) => slots
                .try_finish()
                .map_err(|_| invalid("asset output count differed from admission"))?,
            Slots::Unbounded(slots) => ExactArrayStorage::shared_unbounded(slots),
        };
        Ok((slots, self.shape))
    }
}

struct ShortText {
    bytes: [u8; 128],
    len: usize,
}

impl ShortText {
    fn new() -> Self {
        Self {
            bytes: [0; 128],
            len: 0,
        }
    }
    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).expect("written UTF-8 text")
    }
}

impl fmt::Write for ShortText {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        let end = self.len.checked_add(value.len()).ok_or(fmt::Error)?;
        let output = self.bytes.get_mut(self.len..end).ok_or(fmt::Error)?;
        output.copy_from_slice(value.as_bytes());
        self.len = end;
        Ok(())
    }
}
