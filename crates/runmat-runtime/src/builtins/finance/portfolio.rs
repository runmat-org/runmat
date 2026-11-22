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
use runmat_value::{NumericDType, ObjectInstance, PortfolioCovarianceCertificate, Tensor, Value};
use std::ops::AsyncFnMut;

#[cfg(any(test, feature = "portfolio-qualification"))]
#[path = "portfolio/frontier.rs"]
mod frontier;
#[path = "portfolio/asset_names.rs"]
mod asset_names;
#[path = "portfolio/bound_type.rs"]
mod bound_type;
#[path = "portfolio/bounds.rs"]
mod bounds;
#[path = "portfolio/box_budget.rs"]
mod box_budget;
#[path = "portfolio/linear.rs"]
mod linear;
#[path = "portfolio/moments.rs"]
mod moments;
#[path = "portfolio/covariance.rs"]
mod covariance;
#[path = "portfolio/evaluation.rs"]
mod evaluation;
#[path = "portfolio/costs.rs"]
mod costs;
#[path = "portfolio/groups.rs"]
mod groups;
#[cfg(any(test, feature = "portfolio-qualification"))]
#[path = "portfolio/turnover.rs"]
mod turnover;
#[path = "portfolio/invocation.rs"]
mod invocation;
#[cfg(feature = "portfolio-qualification")]
#[path = "portfolio/qualification.rs"]
pub(crate) mod qualification;

use runmat_builtins::PortfolioProperty as Property;

type Fields<'a> = [Option<&'a Value>; Property::ALL.len()];

fn authored_fields(base: &ObjectInstance) -> BuiltinResult<Fields<'_>> {
    if !base.class_name().is(standard::PORTFOLIO)
        || !base.is_authored_portfolio()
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

fn has_asset_contents(fields: &Fields<'_>) -> bool {
    Property::VECTORS
        .into_iter()
        .chain([
            Property::AssetCovar,
            Property::AEquality,
            Property::AInequality,
            Property::AssetList,
            Property::GroupMatrix,
            Property::BoundType,
        ])
        .any(|property| fields[property as usize].is_some_and(|value| !is_empty(value)))
}

fn fixed_asset_count(
    fields: &Fields<'_>,
    requested: Option<&Value>,
) -> BuiltinResult<Option<usize>> {
    let established = asset_count(fields[Property::NumAssets as usize].expect("authored count"))?;
    if established.is_none() && has_asset_contents(fields) {
        return Err(invalid("existing asset inputs require NumAssets"));
    }
    let requested = requested
        .map(|value| {
            asset_count(value)?.ok_or_else(|| invalid("NumAssets must be a positive integer"))
        })
        .transpose()?;
    if established
        .zip(requested)
        .is_some_and(|(old, new)| old != new)
    {
        return Err(invalid("cannot change an established NumAssets"));
    }
    Ok(established.or(requested))
}

fn publish_fields<'a>(
    work: &Work<'_>,
    fields: impl Iterator<Item = (Property, &'a Value)> + Clone,
    covariance: Option<&PortfolioCovarianceCertificate>,
) -> BuiltinResult<RootedValue> {
    work.check()?;
    crate::execution::object::construct_object_with_metadata_in_captured_context(
        work.runtime,
        &work.captured,
        standard::PORTFOLIO.display_name(),
        fields.map(|(property, value)| (property.name(), value)),
        None,
        Some(crate::execution::object::ObjectNativeInitialization::AuthoredPortfolio(covariance)),
    )
}

fn publish_authored_fields(
    work: &Work<'_>,
    receiver: &ObjectInstance,
    fields: Fields<'_>,
) -> BuiltinResult<RootedValue> {
    let proof = moments::retained_certificate(receiver, fields[Property::AssetCovar as usize]);
    publish_fields_with_certificate(work, fields, proof)
}

fn publish_fields_with_certificate(
    work: &Work<'_>,
    fields: Fields<'_>,
    covariance: Option<&PortfolioCovarianceCertificate>,
) -> BuiltinResult<RootedValue> {
    publish_fields(
        work,
        Property::ALL
            .into_iter()
            .zip(fields)
            .map(|(property, value)| (property, value.expect("authored field"))),
        covariance,
    )
}

/// Expose a method's authored pair without reshaping, copying coefficient
/// storage or substituting the solver's internal unconstrained defaults.
fn read_authored_pair(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    method: &'static str,
    properties: [Property; 2],
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 2]> {
    read_authored_properties(runtime, args, method, properties, products)
}

fn read_authored_properties<const N: usize>(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    method: &'static str,
    properties: [Property; N],
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; N]> {
    if !(1..=N).contains(&products) {
        return Err(invalid(
            "invalid output count for Portfolio property getter",
        ));
    }
    let work = Work::capture_for(runtime, method)?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((Value::Object(receiver), supplied)) = args.split_first() else {
        return Err(invalid(
            "Portfolio property getters require an authored receiver",
        ));
    };
    if !supplied.is_empty() {
        return Err(invalid("Portfolio property getters take only a Portfolio"));
    }
    let fields = authored_fields(receiver)?;
    let mut result = std::array::from_fn(|_| None);
    for (slot, property) in result.iter_mut().zip(properties).take(products) {
        let value = fields[property as usize].expect("authored field");
        *slot = Some(RootedValue::in_captured_context(
            value.clone(),
            runtime,
            &work.captured,
        )?);
    }
    work.check()?;
    Ok(result)
}

fn validate_budget_order(lower: Option<f64>, upper: Option<f64>) -> BuiltinResult<()> {
    if lower.zip(upper).is_some_and(|(lower, upper)| lower > upper) {
        return Err(invalid("LowerBudget exceeds UpperBudget"));
    }
    Ok(())
}

async fn construct(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let mut work = Work::capture(runtime)?;
    let _input_roots = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let mut authored: Fields<'_> = [None; Property::ALL.len()];
    let mut source = None;
    let mut start = 0;
    if let Some(Value::Object(base)) = args.get(0) {
        start = 1;
        authored = authored_fields(base)?;
        source = Some(base);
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
    let has_retained_extent = has_asset_contents(&authored);
    if let Some(update) = updates[Property::NumAssets as usize] {
        let requested =
            asset_count(update)?.ok_or_else(|| invalid("NumAssets must be positive"))?;
        if has_retained_extent && original != Some(requested) {
            return Err(invalid(
                "NumAssets cannot change while asset inputs are present",
            ));
        }
    }
    let names_updated = updates[Property::AssetList as usize].is_some();
    let bound_type_updated = updates[Property::BoundType as usize].is_some();
    let clear_initial = updates[Property::InitPort as usize].is_some_and(is_empty);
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
    validate_budget_order(
        scalars[Property::LowerBudget as usize],
        scalars[Property::UpperBudget as usize],
    )?;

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
    let group_matrix =
        groups::matrix_value(authored[Property::GroupMatrix as usize], &mut work).await?;
    if group_matrix.is_some() {
        authored[Property::GroupMatrix as usize] = group_matrix.as_ref();
    }
    let groups = groups::Rows::admit(&authored, &mut work).await?;
    if let Some(group) = &groups {
        let count = group.columns();
        if extent.is_some_and(|known| known != count) {
            return Err(invalid("GroupMatrix column count differs from NumAssets"));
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
    let names =
        asset_names::Names::admit(authored[Property::AssetList as usize], &mut work).await?;
    if extent.is_none() {
        extent = names.as_ref().map(asset_names::Names::len);
    }
    if has_asset_fields && extent.is_none() {
        extent = Some(1);
    }
    let has_costs = [Property::BuyCost, Property::SellCost]
        .into_iter()
        .any(|property| numeric[property as usize].is_some());
    let has_turnover = scalars[Property::Turnover as usize].is_some();
    let derived_initial = if has_turnover {
        let absent = numeric[Property::InitPort as usize].is_none();
        if absent {
            numeric[Property::InitPort as usize] = Some(Real::Scalar(0.));
        }
        absent
    } else {
        costs::default_initial(
            has_costs,
            &mut numeric[Property::InitPort as usize],
            clear_initial,
        )?
    };
    if derived_initial && extent.is_none() {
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
    let inherited = source.and_then(|source| {
        moments::retained_certificate(source, authored[Property::AssetCovar as usize])
    });
    for (property, view) in Property::ALL.into_iter().zip(numeric) {
        if let Some(view) = view {
            if property != Property::AssetCovar || inherited.is_none() {
                view.validate(property, &mut work).await?;
            }
        }
    }
    let bound_types = match authored[Property::BoundType as usize] {
        Some(value) if bound_type_updated => bound_type::BoundTypes::input(value)?,
        Some(value) if !is_empty(value) => Some(bound_type::BoundTypes::Retained(value)),
        _ => None,
    };
    let bound_types = if let Some(bound_types) = bound_types {
        let count = extent.ok_or_else(|| invalid("BoundType requires NumAssets"))?;
        bound_types
            .validate(
                count,
                numeric[Property::LowerBound as usize],
                numeric[Property::UpperBound as usize],
                &mut work,
            )
            .await?;
        Some(bound_types.project(count, &mut work).await?)
    } else {
        None
    };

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
    if let Some(value) = &bound_types {
        projected[Property::BoundType as usize] = value.value().clone();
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
    if let Some(groups) = groups {
        for (property, value) in groups::PROPERTIES
            .into_iter()
            .zip(groups.project(&mut work).await?)
        {
            if let Some(value) = value {
                projected[property as usize] = value;
            }
        }
    }
    let prefix = match authored[Property::DefaultForAssetList as usize] {
        Some(value) => value.clone(),
        None => asset_names::default_prefix(&mut work).await?,
    };
    let uppercase = authored[Property::UppercaseAssetList as usize]
        .cloned()
        .unwrap_or(Value::Bool(false));
    let style = asset_names::Style::admit(&prefix, &uppercase, names_updated)?;
    let list = match names.as_ref() {
        Some(names) => Some(
            names
                .project(
                    extent.expect("asset names establish the extent"),
                    style,
                    &mut work,
                )
                .await?,
        ),
        None => None,
    };
    if let Some(list) = &list {
        projected[Property::AssetList as usize] = list.value().clone();
    }
    projected[Property::DefaultForAssetList as usize] = prefix;
    projected[Property::UppercaseAssetList as usize] = uppercase;
    let certificate = source.and_then(|source| {
        moments::retained_certificate(source, Some(&projected[Property::AssetCovar as usize]))
    });
    let result = publish_fields(
        &work,
        Property::ALL.into_iter().zip(&projected),
        certificate,
    )?;
    if let (Some(names), Some(count)) = (names, extent) {
        names.warn_about_size(count, &work, "Portfolio")?;
    }
    if derived_initial {
        costs::warn_about_initial("Portfolio", has_turnover, &work)?;
    }
    work.check()?;
    Ok(result)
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

#[cfg(test)]
fn retained_tensor(value: &Value, shape: [usize; 2]) -> BuiltinResult<Option<&Tensor>> {
    if is_empty(value) {
        return Ok(None);
    }
    let Value::Tensor(tensor) = value else {
        return Err(invalid(
            "portfolio data must be a canonical real double tensor",
        ));
    };
    if tensor.shape() != shape || tensor.as_f64_slice().is_none() {
        return Err(invalid("portfolio data does not match NumAssets"));
    }
    tensor
        .validate_shape()
        .map_err(|_| invalid("invalid retained portfolio shape"))?;
    Ok(Some(tensor))
}

#[cfg(test)]
fn doubles(tensor: &Tensor) -> &[f64] {
    tensor.as_f64_slice().expect("validated retained double")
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
        Self::capture_for(runtime, "Portfolio")
    }

    fn capture_for(runtime: &'a RuntimeContext, name: &'static str) -> BuiltinResult<Self> {
        Ok(Self {
            runtime,
            captured: CapturedHostAllocation::capture(runtime)
                .map_err(|source| allocation(runtime, source))?,
            cooperation: ScalarCooperation::for_builtin(
                runmat_builtins::BuiltinCatalogIdentity { name },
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
        self.write_double_tensor(shape, async |_, start, values| {
            for (offset, entry) in values.iter_mut().enumerate() {
                *entry = value(start + offset);
            }
            Ok(())
        })
        .await
    }

    async fn write_double_tensor(
        &mut self,
        shape: [usize; 2],
        mut fill: impl AsyncFnMut(&mut Self, usize, &mut [f64]) -> BuiltinResult<()>,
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
                fill(self, chunk * Self::CHUNK, values).await?;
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
            output.resize(end, 0.);
            fill(self, start, &mut output[start..end]).await?;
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
