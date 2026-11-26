//! Stored-datetime numeric components share borrowed input and exact output.
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationCheckpoint, HostAllocationError,
    HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy, RootedValueLease};
use crate::{BuiltinResult, GpuGatherRetry, RuntimeError};
use chrono::NaiveDateTime;
use runmat_value::Value;
mod input;
mod legacy;
mod output;
pub(in crate::builtins::datetime) use input::SerialView;
pub(in crate::builtins::datetime) use legacy::PreparedControl;
pub(in crate::builtins::datetime) use legacy::{map_legacy_component, ComponentKind};

pub(in crate::builtins::datetime) struct Work<'a> {
    runtime: Option<&'a RuntimeContext>,
    label: &'static str,
    owner: Option<HostAllocationCheckpoint>,
    budget: Option<CpuCooperationBudget>,
    quantum: u64,
    remaining: u64,
    pending: u64,
}
impl<'a> Work<'a> {
    fn new(runtime: Option<&'a RuntimeContext>, label: &'static str) -> BuiltinResult<Self> {
        let owner = HostAllocationReceipt::capture_owner(runtime)
            .map_err(|source| allocation_error(runtime, label, source))?;
        Self::with_owner(runtime, label, owner)
    }
    pub(in crate::builtins::datetime) fn with_owner(
        runtime: Option<&'a RuntimeContext>,
        label: &'static str,
        owner: Option<HostAllocationCheckpoint>,
    ) -> BuiltinResult<Self> {
        let quantum = runtime.map_or(256, |runtime| {
            match runtime.execution().cpu_cooperation_policy() {
                CpuCooperationPolicy::NeverYield => 256,
                CpuCooperationPolicy::WorkQuantum(quantum) => quantum.get(),
            }
        });
        let work = Self {
            runtime,
            label,
            owner,
            budget: runtime.map(RuntimeContext::cpu_cooperation),
            quantum,
            remaining: quantum,
            pending: 0,
        };
        work.check()?;
        Ok(work)
    }
    pub(in crate::builtins::datetime) fn check(&self) -> BuiltinResult<()> {
        let check = || {
            if let Some(owner) = &self.owner {
                owner.check(
                    self.runtime
                        .expect("captured allocation owner has a context"),
                )?;
                if HostAllocationReceipt::policy(self.runtime)? != HostAllocationPolicy::Managed {
                    return Err(HostAllocationError::StaleAuthority);
                }
                owner.check_original()
            } else {
                match HostAllocationReceipt::policy(self.runtime)? {
                    HostAllocationPolicy::Unbounded => Ok(()),
                    HostAllocationPolicy::Managed => Err(HostAllocationError::StaleAuthority),
                }
            }
        };
        check().map_err(|source| allocation_error(self.runtime, self.label, source))
    }

    pub(in crate::builtins::datetime) fn admit_output(
        &self,
        plan: HostAllocationPlan,
    ) -> BuiltinResult<Option<HostAllocationReceipt>> {
        self.check()?;
        let receipt = self
            .owner
            .as_ref()
            .map(|owner| HostAllocationReceipt::admit_captured(owner.clone(), plan))
            .transpose()
            .map_err(|source| allocation_error(self.runtime, self.label, source))?;
        self.check()?;
        Ok(receipt)
    }
    fn capacity(&self) -> usize {
        (self.remaining.min(256) - self.pending) as usize
    }
    pub(in crate::builtins::datetime) async fn charge(
        &mut self,
        count: usize,
    ) -> BuiltinResult<()> {
        assert!(
            count <= self.capacity(),
            "calendar work must stay inside its current quantum"
        );
        self.pending += count as u64;
        if self.pending == self.remaining.min(256) {
            self.flush().await?;
        }
        Ok(())
    }
    pub(in crate::builtins::datetime) async fn flush(&mut self) -> BuiltinResult<()> {
        self.check()?;
        if let Some(budget) = &mut self.budget {
            budget.checkpoint(self.pending).await.map_err(|source| {
                never_retry(super::super::datetime_execution_error(self.runtime, source))
            })?;
        }
        self.check()?;
        self.remaining -= self.pending;
        if self.remaining == 0 {
            self.remaining = self.quantum;
        }
        self.pending = 0;
        Ok(())
    }

    pub(in crate::builtins::datetime) async fn cooperate(
        &mut self,
        count: u64,
    ) -> BuiltinResult<()> {
        self.flush().await?;
        self.check()?;
        if let Some(budget) = &mut self.budget {
            budget.checkpoint(count).await.map_err(|source| {
                never_retry(super::super::datetime_execution_error(self.runtime, source))
            })?;
        }
        self.check()
    }
}

fn allocation_error(
    runtime: Option<&RuntimeContext>,
    label: &str,
    source: HostAllocationError,
) -> RuntimeError {
    never_retry(host_allocation_runtime_error(
        runtime,
        "RunMat:datetime:ComponentOutput",
        format!("{label}: stored calendar component allocation failed; {source}"),
        source,
    ))
}

fn never_retry(mut error: RuntimeError) -> RuntimeError {
    error.gpu_gather_retry = GpuGatherRetry::Never;
    error
}

pub(in crate::builtins::datetime) async fn map(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    label: &'static str,
    extract: impl Fn(&NaiveDateTime) -> f64,
) -> BuiltinResult<Value> {
    let mut work = Work::new(runtime, label)?;
    let _roots = if let Some(runtime) = runtime {
        RootedValueLease::for_values_iterator_in_context(std::iter::once(value), runtime)
            .map_err(never_retry)?
    } else {
        RootedValueLease::for_values(std::iter::once(value))
            .map_err(|source| never_retry(source.into_runtime_error()))?
    };
    work.check()?;
    // A zoned array reads its components from the clock times themselves,
    // which keep nanoseconds; serial dates resolve only about 10 microseconds.
    if let Value::Object(object) = value {
        if let Some((clocks, shape)) =
            super::super::local_clocks_for_zoned_object(object).map_err(never_retry)?
        {
            let mut values = Vec::with_capacity(clocks.len());
            for chunk in clocks.chunks(256) {
                for clock in chunk {
                    values.push(clock.as_ref().map_or(f64::NAN, &extract));
                }
                work.cooperate(chunk.len() as u64).await?;
            }
            work.check()?;
            if values.len() == 1 {
                return Ok(Value::Num(values[0]));
            }
            let receipt = output::admit(&work, &shape, 0)?;
            let mut output = output::Output::new(&work, &shape, values.len(), receipt.as_ref())?;
            for (index, component) in values.into_iter().enumerate() {
                output.set(index, component);
            }
            output.check(&work)?;
            return output.finish(&work);
        }
    }
    let source = SerialView::borrow(value)?;
    if source.len() == 1 {
        work.charge(1).await?;
        let result = Value::Num(super::stored_datetime_component(source.at(0), &extract)?);
        work.flush().await?;
        work.check()?;
        return Ok(result);
    }
    let SerialView::Tensor(tensor) = &source else {
        unreachable!("inline serials are scalar")
    };
    // Keep the canonical receipt outside the output enum. Its borrowed
    // capability remains live through construction, all awaits and finish.
    let receipt = output::admit(&work, tensor.shape(), 0)?;
    let mut output = output::Output::new(&work, tensor.shape(), tensor.len(), receipt.as_ref())?;
    let mut start = 0;
    while start < source.len() {
        output.check(&work)?;
        let count = work.capacity().min(source.len() - start);
        for index in start..start + count {
            output.set(
                index,
                super::stored_datetime_component(source.at(index), &extract)?,
            );
        }
        work.charge(count).await?;
        output.check(&work)?;
        start += count;
    }
    work.flush().await?;
    output.check(&work)?;
    output.finish(&work)
}
