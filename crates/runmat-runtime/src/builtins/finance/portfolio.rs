//! Selected, value-semantic construction of the authored mean–variance data.
//!
//! The public class is gated until the rest of its property and method
//! contracts are available. Construction does not solve the problem or
//! certify positive semidefiniteness and feasibility.

use crate::builtins::math::optim::common::ScalarCooperation;
use crate::call::FunctionArgumentView;
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueLease};
use crate::{BuiltinResult, RuntimeError};
use runmat_types::standard;
use runmat_value::{NumericDType, ObjectInstance, Tensor, Value};

#[path = "portfolio/frontier.rs"]
mod frontier;
#[path = "portfolio/linear.rs"]
mod linear;

#[derive(Clone, Copy)]
enum Property {
    Name,
    NumAssets,
    AssetMean,
    AssetCovar,
    InitPort,
    RiskFreeRate,
    LowerBound,
    UpperBound,
    LowerBudget,
    UpperBudget,
    AEquality,
    BEquality,
    AInequality,
    BInequality,
}

impl Property {
    const ALL: [Self; 14] = [
        Self::Name,
        Self::NumAssets,
        Self::AssetMean,
        Self::AssetCovar,
        Self::InitPort,
        Self::RiskFreeRate,
        Self::LowerBound,
        Self::UpperBound,
        Self::LowerBudget,
        Self::UpperBudget,
        Self::AEquality,
        Self::BEquality,
        Self::AInequality,
        Self::BInequality,
    ];
    const VECTORS: [Self; 4] = [
        Self::AssetMean,
        Self::InitPort,
        Self::LowerBound,
        Self::UpperBound,
    ];
    const SCALARS: [Self; 3] = [Self::RiskFreeRate, Self::LowerBudget, Self::UpperBudget];
    const LINEAR: [(Self, Self); 2] = [
        (Self::AEquality, Self::BEquality),
        (Self::AInequality, Self::BInequality),
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Name => "Name",
            Self::NumAssets => "NumAssets",
            Self::AssetMean => "AssetMean",
            Self::AssetCovar => "AssetCovar",
            Self::InitPort => "InitPort",
            Self::RiskFreeRate => "RiskFreeRate",
            Self::LowerBound => "LowerBound",
            Self::UpperBound => "UpperBound",
            Self::LowerBudget => "LowerBudget",
            Self::UpperBudget => "UpperBudget",
            Self::AEquality => "AEquality",
            Self::BEquality => "bEquality",
            Self::AInequality => "AInequality",
            Self::BInequality => "bInequality",
        }
    }

    fn targets(name: &str) -> ([Self; 2], usize) {
        for property in Self::ALL {
            let shortcuts: &[&str] = match property {
                Self::NumAssets => &["n", "num"],
                Self::AssetMean => &["mean"],
                Self::AssetCovar => &["covar"],
                Self::RiskFreeRate => &["rfr"],
                Self::LowerBound => &["lb"],
                Self::UpperBound => &["ub"],
                Self::AEquality => &["ae"],
                Self::BEquality => &["be"],
                Self::AInequality => &["ai"],
                Self::BInequality => &["bi"],
                _ => &[],
            };
            if name.eq_ignore_ascii_case(property.name())
                || shortcuts
                    .iter()
                    .any(|short| name.eq_ignore_ascii_case(short))
            {
                return ([property, property], 1);
            }
        }
        if name.eq_ignore_ascii_case("budget") {
            return ([Self::LowerBudget, Self::UpperBudget], 2);
        }
        ([Self::Name; 2], 0)
    }

    fn finite(self, x: f64) -> bool {
        match self {
            Self::LowerBound | Self::LowerBudget => x.is_finite() || x == f64::NEG_INFINITY,
            Self::UpperBound | Self::UpperBudget => x.is_finite() || x == f64::INFINITY,
            _ => x.is_finite(),
        }
    }
}

type Fields<'a> = [Option<&'a Value>; Property::ALL.len()];

fn authored_fields(base: &ObjectInstance) -> BuiltinResult<Fields<'_>> {
    if !base.class_name().is(standard::PORTFOLIO)
        || base.selected_class().is_some()
        || base.properties().len() != Property::ALL.len()
    {
        return Err(invalid(
            "expected an authored Portfolio with supported properties",
        ));
    }
    let mut fields = [None; Property::ALL.len()];
    for property in Property::ALL {
        fields[property as usize] = Some(
            base.property(property.name())
                .ok_or_else(|| invalid("authored Portfolio is missing a canonical property"))?,
        );
    }
    Ok(fields)
}

async fn construct(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let mut work = Work::capture(runtime)?;
    let _input_roots = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let mut authored: Fields<'_> = [None; Property::ALL.len()];
    let mut start = 0;
    if let Some(Value::Object(base)) = args.get(0) {
        start = 1;
        authored = authored_fields(base)?;
    }
    if !(args.len() - start).is_multiple_of(2) {
        return Err(invalid("expected property name/value pairs"));
    }
    let mut updates: Fields<'_> = [None; Property::ALL.len()];
    for index in (start..args.len()).step_by(2) {
        work.completed(1).await?;
        if !is_text(&args[index]) {
            return Err(invalid("expected a text property name"));
        }
        let name =
            crate::call::argument_text::convert_captured(&args[index], runtime, &work.captured)?;
        let (targets, len) = Property::targets(name.as_str());
        if len == 0 {
            return Err(invalid("unknown or not yet supported property"));
        }
        for property in &targets[..len] {
            if updates[*property as usize]
                .replace(&args[index + 1])
                .is_some()
            {
                return Err(invalid("duplicate property"));
            }
        }
    }
    let original = authored[Property::NumAssets as usize]
        .map(asset_count)
        .transpose()?
        .flatten();
    let has_retained_extent = Property::VECTORS
        .into_iter()
        .chain([
            Property::AssetCovar,
            Property::AEquality,
            Property::AInequality,
        ])
        .any(|property| authored[property as usize].is_some_and(|v| !is_empty(v)));
    if let Some(update) = updates[Property::NumAssets as usize] {
        let requested =
            asset_count(update)?.ok_or_else(|| invalid("NumAssets must be positive"))?;
        if has_retained_extent && original != Some(requested) {
            return Err(invalid(
                "NumAssets cannot change while asset inputs are present",
            ));
        }
    }
    for (field, update) in authored.iter_mut().zip(updates) {
        if update.is_some() {
            *field = update;
        }
    }

    let description = authored[Property::Name as usize].filter(|value| !is_empty(value));
    if description.is_some_and(|value| !is_text(value)) {
        return Err(invalid(
            "Name must be a character row or a nonmissing string scalar",
        ));
    }
    let mut scalars = [None; Property::ALL.len()];
    for property in Property::SCALARS {
        scalars[property as usize] = optional_real(authored[property as usize], property)?
            .map(|numeric| numeric.scalar_value(property))
            .transpose()?;
    }
    if let (Some(lower), Some(upper)) = (
        scalars[Property::LowerBudget as usize],
        scalars[Property::UpperBudget as usize],
    ) {
        if lower > upper {
            return Err(invalid("LowerBudget exceeds UpperBudget"));
        }
    }

    // Resolve explicit and nonscalar evidence first within each call. A
    // scalar dimensioned property establishes one asset only if neither
    // this call nor its original value establishes another extent.
    let mut extent = authored[Property::NumAssets as usize]
        .map(asset_count)
        .transpose()?
        .flatten();
    let constraints = linear::Constraints::admit(&authored, &mut work).await?;
    for pair in constraints.pairs().into_iter().flatten() {
        let count = pair.columns();
        if extent.is_some_and(|known| known != count) {
            return Err(invalid(
                "linear constraint column count differs from NumAssets",
            ));
        }
        extent = Some(count);
    }
    let mut numeric = [None; Property::ALL.len()];
    let mut has_asset_fields = false;
    for property in Property::VECTORS.into_iter().chain([Property::AssetCovar]) {
        let view = optional_real(authored[property as usize], property)?;
        if let Some(view) = view {
            has_asset_fields = true;
            let count = view.asset_extent(property)?;
            if count != 1 {
                if extent.is_some_and(|known| known != count) {
                    return Err(invalid("incompatible asset dimensions"));
                }
                extent = Some(count);
            }
        }
        numeric[property as usize] = view;
    }
    if has_asset_fields && extent.is_none() {
        extent = Some(1);
    }
    if let (Some(lower), Some(upper)) = (
        numeric[Property::LowerBound as usize],
        numeric[Property::UpperBound as usize],
    ) {
        // Compare only authored elements. Two scalar bounds may describe a
        // very large proposed universe that cannot pass allocation admission.
        let count = lower.parts().0.len().max(upper.parts().0.len());
        for start in (0..count).step_by(Work::CHUNK) {
            let end = count.min(start.saturating_add(Work::CHUNK));
            for index in start..end {
                if lower.vector_value(index) > upper.vector_value(index) {
                    return Err(invalid("LowerBound exceeds UpperBound"));
                }
            }
            work.completed(end - start).await?;
        }
    }
    for (property, view) in Property::ALL.into_iter().zip(numeric) {
        if let Some(view) = view {
            view.validate(property, &mut work).await?;
        }
    }

    let empty = work
        .tensor([0, 0], |_| unreachable!("empty tensor"))
        .await?;
    let mut projected = std::array::from_fn::<_, { Property::ALL.len() }, _>(|_| empty.clone());
    if let Some(value) = description {
        projected[Property::Name as usize] = value.clone();
    }
    if let Some(count) = extent {
        projected[Property::NumAssets as usize] = Value::Num(count as f64);
    }
    for property in Property::SCALARS {
        if let Some(value) = scalars[property as usize] {
            projected[property as usize] = Value::Num(value);
        }
    }
    for property in Property::VECTORS.into_iter().chain([Property::AssetCovar]) {
        let Some(view) = numeric[property as usize] else {
            continue;
        };
        let assets = extent.expect("numeric fields establish an asset extent");
        projected[property as usize] = view.project(property, assets, &mut work).await?;
    }
    for ((matrix_key, rhs_key), pair) in Property::LINEAR.into_iter().zip(constraints.pairs()) {
        if let Some(pair) = pair {
            projected[matrix_key as usize] = pair.matrix().clone();
            projected[rhs_key as usize] = pair.project_rhs(rhs_key, &mut work).await?;
        }
    }
    work.check()?;
    crate::execution::object::construct_object_with_metadata_in_captured_context(
        runtime,
        &work.captured,
        standard::PORTFOLIO.display_name(),
        Property::ALL
            .iter()
            .zip(&projected)
            .map(|(property, value)| (property.name(), value)),
        None,
        None,
    )
}

fn invalid(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("Portfolio: {detail}"))
        .with_identifier("RunMat:Portfolio:InvalidInput")
        .with_builtin("Portfolio")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn is_text(value: &Value) -> bool {
    match value {
        Value::CharArray(chars) => {
            chars.shape.len() == 2 && chars.rows == 1 && chars.validate_layout().is_ok()
        }
        Value::String(text) => text.as_str().is_some(),
        Value::StringArray(strings) => {
            strings.shape() == [1, 1]
                && strings.validate_layout().is_ok()
                && strings.data()[0].as_str().is_some()
        }
        _ => false,
    }
}

fn is_empty(value: &Value) -> bool {
    matches!(value, Value::Tensor(t) if t.shape() == [0, 0] && t.is_empty() && t.numeric_dtype() == NumericDType::F64)
}

fn asset_count(value: &Value) -> BuiltinResult<Option<usize>> {
    let Some(view) = optional_real(Some(value), Property::NumAssets)? else {
        return Ok(None);
    };
    let n = view.scalar_value(Property::NumAssets)?;
    // Reject before converting so a large double cannot saturate as usize.
    let upper = (1_u128 << usize::BITS) as f64;
    if n < 1.0 || n.fract() != 0.0 || n >= upper {
        return Err(invalid(
            "NumAssets must be a representable positive integer",
        ));
    }
    Ok(Some(n as usize))
}

#[derive(Clone, Copy)]
enum Real<'a> {
    Scalar(f64),
    Tensor(&'a Tensor, &'a [f64], [usize; 2]),
}

fn optional_real(value: Option<&Value>, property: Property) -> BuiltinResult<Option<Real<'_>>> {
    let Some(value) = value.filter(|value| !is_empty(value)) else {
        return Ok(None);
    };
    match value {
        Value::Num(value) => Ok(Some(Real::Scalar(*value))),
        Value::Tensor(tensor) => {
            let [rows, columns] = tensor.shape() else {
                return Err(invalid(
                    "numeric Portfolio properties must be two-dimensional",
                ));
            };
            tensor
                .validate_shape()
                .map_err(|_| invalid("invalid authored numeric shape"))?;
            let data = tensor
                .as_f64_slice()
                .ok_or_else(|| invalid("expected real double data"))?;
            if data.is_empty() {
                return Err(invalid("an omitted numeric property must be []"));
            }
            Ok(Some(Real::Tensor(tensor, data, [*rows, *columns])))
        }
        _ => Err(invalid(match property {
            Property::AssetCovar => "AssetCovar requires real double data",
            _ => "expected a real double numeric property",
        })),
    }
}

impl Real<'_> {
    fn parts(&self) -> (&[f64], [usize; 2]) {
        match self {
            Self::Scalar(number) => (std::slice::from_ref(number), [1, 1]),
            Self::Tensor(_, data, shape) => (data, *shape),
        }
    }

    fn scalar_value(self, property: Property) -> BuiltinResult<f64> {
        let (data, _) = self.parts();
        match data {
            [x] if property.finite(*x) => Ok(*x),
            _ => Err(invalid("expected a valid real double scalar")),
        }
    }

    fn asset_extent(self, property: Property) -> BuiltinResult<usize> {
        let (data, [rows, columns]) = self.parts();
        if rows == 1 || columns == 1 {
            return Ok(data.len());
        }
        if matches!(property, Property::AssetCovar) && rows == columns {
            return Ok(rows);
        }
        Err(invalid(
            "expected an asset vector or a square covariance matrix",
        ))
    }

    fn vector_value(self, index: usize) -> f64 {
        let (data, _) = self.parts();
        data[if data.len() == 1 { 0 } else { index }]
    }

    async fn validate(self, property: Property, work: &mut Work<'_>) -> BuiltinResult<()> {
        let (data, [rows, columns]) = self.parts();
        let covariance = matches!(property, Property::AssetCovar);
        for (chunk, values) in data.chunks(Work::CHUNK).enumerate() {
            for (offset, &value) in values.iter().enumerate() {
                if !property.finite(value) {
                    return Err(invalid("nonfinite authored value"));
                }
                if covariance {
                    if rows == 1 || columns == 1 {
                        if value < 0.0 {
                            return Err(invalid("AssetCovar has a negative variance"));
                        }
                    } else {
                        let index = chunk * Work::CHUNK + offset;
                        let (row, column) = (index % rows, index / rows);
                        if value != data[column + row * rows] {
                            return Err(invalid("AssetCovar must be symmetric"));
                        }
                        if row == column && value < 0.0 {
                            return Err(invalid("AssetCovar has a negative variance"));
                        }
                    }
                }
            }
            work.completed(values.len()).await?;
        }
        Ok(())
    }

    async fn project(
        self,
        property: Property,
        assets: usize,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Value> {
        if matches!(property, Property::AssetCovar) {
            if let Self::Tensor(source, _, shape) = self {
                if shape == [assets, assets] {
                    return Ok(Value::Tensor(source.clone()));
                }
            }
            work.tensor([assets, assets], |index| {
                let (row, column) = (index % assets, index / assets);
                if row == column {
                    self.vector_value(row)
                } else {
                    0.0
                }
            })
            .await
        } else {
            if let Self::Tensor(source, _, shape) = self {
                if shape == [assets, 1] {
                    return Ok(Value::Tensor(source.clone()));
                }
            }
            work.tensor([assets, 1], |index| self.vector_value(index))
                .await
        }
    }
}

struct Work<'a> {
    runtime: &'a RuntimeContext,
    captured: CapturedHostAllocation,
    cooperation: ScalarCooperation,
}

impl<'a> Work<'a> {
    const CHUNK: usize = 1024;

    fn capture(runtime: &'a RuntimeContext) -> BuiltinResult<Self> {
        Ok(Self {
            runtime,
            captured: CapturedHostAllocation::capture(runtime)
                .map_err(|source| allocation(runtime, source))?,
            cooperation: ScalarCooperation::for_builtin(
                runmat_builtins::BuiltinCatalogIdentity { name: "Portfolio" },
                Some(runtime),
            ),
        })
    }

    fn check(&self) -> BuiltinResult<()> {
        self.captured
            .check(self.runtime)
            .map_err(|source| allocation(self.runtime, source))
    }

    async fn completed(&mut self, count: usize) -> BuiltinResult<()> {
        self.check()?;
        self.cooperation.completed(count as u64).await?;
        self.check()
    }

    async fn tensor(
        &mut self,
        shape: [usize; 2],
        value: impl Fn(usize) -> f64,
    ) -> BuiltinResult<Value> {
        let runtime = self.runtime;
        let failure = |source| allocation(runtime, source);
        self.check()?;
        let count = shape[0]
            .checked_mul(shape[1])
            .ok_or_else(|| failure(HostAllocationError::Overflow))?;
        let bytes = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape)
            .map_err(failure)?;
        let plan = HostAllocationPlan::new(0, bytes).map_err(failure)?;
        if let Some(receipt) = self.captured.admit(runtime, plan).map_err(failure)? {
            let mut output = receipt
                .exact_output_tensor(runtime, NumericDType::F64, &shape)
                .map_err(failure)?;
            let data = output.as_f64_slice_mut().expect("double tensor");
            for (chunk, values) in data.chunks_mut(Self::CHUNK).enumerate() {
                for (offset, entry) in values.iter_mut().enumerate() {
                    *entry = value(chunk * Self::CHUNK + offset);
                }
                self.completed(values.len()).await?;
                receipt.checkpoint(runtime).map_err(failure)?;
            }
            self.check()?;
            return output
                .into_tensor()
                .map(Value::Tensor)
                .map_err(|source| failure(source.into()));
        }
        let mut output =
            runmat_value::exact_capacity_vec(count).map_err(|source| failure(source.into()))?;
        for start in (0..count).step_by(Self::CHUNK) {
            let end = count.min(start.saturating_add(Self::CHUNK));
            output.extend((start..end).map(&value));
            self.completed(end - start).await?;
        }
        self.check()?;
        Tensor::new(output, shape.to_vec())
            .map(Value::Tensor)
            .map_err(|_| invalid("invalid output shape"))
    }
}

fn allocation(runtime: &RuntimeContext, source: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:Portfolio:Allocation",
        "Portfolio authored data admission failed",
        source,
    )
}

#[cfg(test)]
#[path = "portfolio/tests.rs"]
mod tests;
