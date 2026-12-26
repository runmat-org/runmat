//! Locate event roots only on accepted steps, independently of output sampling.
use super::super::{common::EventHistory, values::real_vector};
use super::{check_cancellation, ode_error, BuiltinResult, OdeInput, StepAttempt, Value};

struct Sample {
    values: Vec<f64>,
    terminal: Vec<f64>,
    direction: Vec<f64>,
}

pub(super) struct Detector<'a> {
    name: &'a str,
    input: &'a OdeInput,
    callback: &'a Value,
    previous: Sample,
}

async fn sample(
    name: &str,
    input: &OdeInput,
    callback: &Value,
    t: f64,
    y: &[f64],
) -> BuiltinResult<Sample> {
    check_cancellation(name, input.runtime.as_ref())?;
    let state = super::rhs::state_argument(name, input, y)?;
    let handle = crate::canonicalize_callback_handle_for_semantic_resolution(callback.clone())?;
    let args = [Value::Num(t), state];
    let output = match input.runtime.as_ref() {
        Some(runtime) => {
            crate::call_feval_sequence_async_with_outputs_in_context(runtime, handle, &args, 3)
                .await?
        }
        None => crate::call_feval_sequence_async_with_outputs(handle, &args, 3).await?,
    };
    check_cancellation(name, input.runtime.as_ref())?;
    let invalid = || {
        ode_error(name,format!("{name}: Events must return finite value, terminal and direction vectors of matching length"))
    };
    let [values, terminal, direction] = output.value().as_slice() else {
        return Err(invalid());
    };
    for value in [values, terminal, direction] {
        let dims = crate::builtins::common::shape::value_dimensions(value).await?;
        if !dims.contains(&0) && dims.iter().filter(|&&n| n > 1).count() > 1 {
            return Err(invalid());
        }
    }
    let values = real_vector(name, values.clone()).await?;
    let terminal = real_vector(name, terminal.clone()).await?;
    let mut direction = real_vector(name, direction.clone()).await?;
    if direction.is_empty() {
        direction.resize(values.len(), 0.0);
    }
    if terminal.len() != values.len()
        || direction.len() != values.len()
        || values.iter().any(|x| !x.is_finite())
        || terminal.iter().any(|&x| x != 0.0 && x != 1.0)
        || direction.iter().any(|&x| x != 0.0 && x != 1.0 && x != -1.0)
    {
        return Err(invalid());
    }
    Ok(Sample {
        values,
        terminal,
        direction,
    })
}

struct Interval<'a> {
    start: f64,
    end: f64,
    y: &'a [f64],
    step: &'a StepAttempt,
}

impl<'a> Detector<'a> {
    pub(super) async fn start(
        name: &'a str,
        input: &'a OdeInput,
        callback: &'a Value,
    ) -> BuiltinResult<Self> {
        let previous = sample(name, input, callback, input.tspan[0], &input.y0).await?;
        Ok(Self {
            name,
            input,
            callback,
            previous,
        })
    }

    async fn evaluate(&self, t: f64, y: &[f64]) -> BuiltinResult<Sample> {
        let current = sample(self.name, self.input, self.callback, t, y).await?;
        if current.values.len() != self.previous.values.len() {
            return Err(ode_error(
                self.name,
                format!(
                    "{}: Events changed the number of event functions",
                    self.name
                ),
            ));
        }
        Ok(current)
    }

    async fn root(
        &self,
        interval: &Interval<'_>,
        index: usize,
        end_value: f64,
    ) -> BuiltinResult<(f64, Vec<f64>)> {
        let Interval {
            start,
            end,
            y,
            step,
        } = *interval;
        let mut left = start;
        let mut right = end;
        let mut state = step.y_next.clone();
        if end_value == 0.0 {
            return Ok((right, state));
        }
        let positive = self.previous.values[index] > 0.0;
        // Keep the first point on the far side of the crossing. In particular,
        // never report the initial endpoint twice on adjacent steps.
        loop {
            let mid = left + (right - left) * 0.5;
            if mid == left
                || mid == right
                || (right - left).abs() <= 8.0 * f64::EPSILON * start.abs().max(end.abs())
            {
                return Ok((right, state));
            }
            let theta = (mid - start) / (end - start);
            let row = if let Some(poly) = &step.interpolant {
                poly.evaluate(
                    self.name,
                    self.input.runtime.as_ref(),
                    y,
                    &step.y_next,
                    end - start,
                    theta,
                )
                .await?
            } else {
                // Backward Euler has first-order accuracy.
                y.iter()
                    .zip(&step.y_next)
                    .map(|(&a, &b)| (1.0 - theta) * a + theta * b)
                    .collect()
            };
            let value = self.evaluate(mid, &row).await?.values[index];
            if value == 0.0 {
                return Ok((mid, row));
            }
            if (value > 0.0) == positive {
                left = mid;
            } else {
                right = mid;
                state = row;
            }
        }
    }

    pub(super) async fn advance(
        &mut self,
        start: f64,
        end: f64,
        y: &[f64],
        step: &StepAttempt,
        first: bool,
        history: &mut EventHistory,
    ) -> BuiltinResult<Option<(f64, Vec<f64>)>> {
        let current = self.evaluate(end, &step.y_next).await?;
        let mut roots = Vec::new();
        let interval = Interval {
            start,
            end,
            y,
            step,
        };
        for (index, (&a, &b)) in self.previous.values.iter().zip(&current.values).enumerate() {
            let direction = current.direction[index];
            if (a < 0.0 && b >= 0.0 && direction >= 0.0)
                || (a > 0.0 && b <= 0.0 && direction <= 0.0)
            {
                let (time, state) = self.root(&interval, index, b).await?;
                roots.push((time, index, state));
            }
        }
        roots.sort_by(|a, b| {
            if end > start {
                a.0.total_cmp(&b.0)
            } else {
                b.0.total_cmp(&a.0)
            }
        });
        let mut stop = None;
        for (time, index, state) in roots {
            if let Some((limit, _)) = &stop {
                if time != *limit {
                    break;
                }
            }
            let terminal = current.terminal[index] == 1.0;
            if terminal && !first {
                stop = Some((time, state.clone()));
            }
            history.times.push(time);
            history.indices.push((index + 1) as f64);
            history.rows.push(state);
            // First-step terminal events are recorded but do not halt integration.
            if first && terminal {
                break;
            }
        }
        self.previous = current;
        Ok(stop)
    }
}
