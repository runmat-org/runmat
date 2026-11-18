//! Native-precision GRU equations using the recurrent geometry and tape.

use super::forward::trace_index;
use super::gates::{gate, gate_derivative, state, state_derivative, Real};
use super::geometry::{Geometry, GruResetMode, OutputMode};

const RESET_PRE: usize = 0;
const UPDATE_PRE: usize = 1;
const CANDIDATE_PRE: usize = 2;
const RESET: usize = 3;
const UPDATE: usize = 4;
const CANDIDATE: usize = 5;
const HIDDEN: usize = 6;
const RECURRENT_CANDIDATE: usize = 7;
pub(super) const TRACE_SLOTS: usize = 8;

pub(super) fn forward_values<T: Real>(
    x: &[T],
    w: &[T],
    r: &[T],
    b: &[T],
    h0: Option<&[T]>,
    g: &Geometry,
    mode: GruResetMode,
    capture: bool,
) -> (Vec<T>, Vec<T>, Option<Vec<T>>) {
    let units = g.options.hidden_size;
    let rows = 3 * units;
    let mut output = vec![T::zero(); g.output_axes.element_count()];
    let mut terminal = vec![T::zero(); units * g.batches];
    let mut trace = capture.then(|| vec![T::zero(); TRACE_SLOTS * units * g.batches * g.steps]);
    for batch in 0..g.batches {
        let mut previous = (0..units)
            .map(|unit| h0.map_or(T::zero(), |value| value[g.state_offset(0, unit, batch)]))
            .collect::<Vec<_>>();
        let mut hidden = vec![T::zero(); units];
        let mut reset = vec![T::zero(); units];
        let mut update = vec![T::zero(); units];
        for time in 0..g.steps {
            let input_sum = |row: usize| {
                (0..g.input_channels).fold(b[row], |sum, channel| {
                    sum + w[row + channel * rows] * x[g.input_offset(channel, batch, time)]
                })
            };
            let recurrent_bias = |row: usize| {
                if mode.bias_sets() == 2 {
                    b[row + rows]
                } else {
                    T::zero()
                }
            };
            for unit in 0..units {
                for (pre_slot, results) in [(RESET_PRE, &mut reset), (UPDATE_PRE, &mut update)] {
                    let row = pre_slot * units + unit;
                    let pre = (0..units).fold(input_sum(row) + recurrent_bias(row), |sum, j| {
                        sum + r[row + j * rows] * previous[j]
                    });
                    results[unit] = gate(g.options.gate_activation, pre);
                    if let Some(trace) = &mut trace {
                        trace[trace_index(g, pre_slot, 0, batch, time, unit)] = pre;
                        trace[trace_index(g, pre_slot + RESET, 0, batch, time, unit)] =
                            results[unit];
                    }
                }
            }
            for unit in 0..units {
                let row = 2 * units + unit;
                let recurrent = (0..units).fold(recurrent_bias(row), |sum, j| {
                    let prior = if mode == GruResetMode::BeforeMultiplication {
                        reset[j] * previous[j]
                    } else {
                        previous[j]
                    };
                    sum + r[row + j * rows] * prior
                });
                let pre = input_sum(row)
                    + if mode == GruResetMode::BeforeMultiplication {
                        recurrent
                    } else {
                        reset[unit] * recurrent
                    };
                let candidate = state(g.options.state_activation, pre);
                hidden[unit] =
                    (T::one() - update[unit]) * candidate + update[unit] * previous[unit];
                if let Some(trace) = &mut trace {
                    for (slot, value) in [
                        (CANDIDATE_PRE, pre),
                        (CANDIDATE, candidate),
                        (HIDDEN, hidden[unit]),
                        (RECURRENT_CANDIDATE, recurrent),
                    ] {
                        trace[trace_index(g, slot, 0, batch, time, unit)] = value;
                    }
                }
                if g.options.output_mode == OutputMode::Sequence || time + 1 == g.steps {
                    output[g.output_offset(unit, batch, time)] = hidden[unit];
                }
            }
            std::mem::swap(&mut previous, &mut hidden);
        }
        terminal[batch * units..(batch + 1) * units].copy_from_slice(&previous);
    }
    (output, terminal, trace)
}

type Gradients<T> = (Vec<T>, Vec<T>, Vec<T>, Vec<T>, Vec<T>);

pub(super) fn backward_values<T: Real>(
    x: &[T],
    w: &[T],
    r: &[T],
    h0: Option<&[T]>,
    dy: &[T],
    terminal_gradient: Option<&[T]>,
    trace: &[T],
    g: &Geometry,
    mode: GruResetMode,
) -> Gradients<T> {
    let units = g.options.hidden_size;
    let rows = 3 * units;
    let separate_bias = mode.bias_sets() == 2;
    let before = mode == GruResetMode::BeforeMultiplication;
    let mut dx = vec![T::zero(); x.len()];
    let mut dw = vec![T::zero(); w.len()];
    let mut dr = vec![T::zero(); r.len()];
    let mut db = vec![T::zero(); rows * mode.bias_sets()];
    let mut dh0 = vec![T::zero(); units * g.state_batch];
    for batch in 0..g.batches {
        let mut carry = (0..units)
            .map(|unit| terminal_gradient.map_or(T::zero(), |value| value[batch * units + unit]))
            .collect::<Vec<_>>();
        let mut candidate_pre = vec![T::zero(); units];
        let mut reset_pre = vec![T::zero(); units];
        let mut update_pre = vec![T::zero(); units];
        let mut previous = vec![T::zero(); units];
        for time in (0..g.steps).rev() {
            let sample = |slot, step, unit| trace[trace_index(g, slot, 0, batch, step, unit)];
            for unit in 0..units {
                previous[unit] = if time == 0 {
                    h0.map_or(T::zero(), |value| value[g.state_offset(0, unit, batch)])
                } else {
                    sample(HIDDEN, time - 1, unit)
                };
                let mut dh = carry[unit];
                if g.options.output_mode == OutputMode::Sequence || time + 1 == g.steps {
                    dh += dy[g.output_offset(unit, batch, time)];
                }
                let update = sample(UPDATE, time, unit);
                let candidate = sample(CANDIDATE, time, unit);
                carry[unit] = dh * update;
                update_pre[unit] = dh
                    * (previous[unit] - candidate)
                    * gate_derivative(
                        g.options.gate_activation,
                        sample(UPDATE_PRE, time, unit),
                        update,
                    );
                candidate_pre[unit] = dh
                    * (T::one() - update)
                    * state_derivative(
                        g.options.state_activation,
                        sample(CANDIDATE_PRE, time, unit),
                        candidate,
                    );
            }
            if before {
                for unit in 0..units {
                    let reset = sample(RESET, time, unit);
                    let d_product = (0..units).fold(T::zero(), |sum, out| {
                        sum + candidate_pre[out] * r[2 * units + out + unit * rows]
                    });
                    carry[unit] += d_product * reset;
                    reset_pre[unit] = d_product
                        * previous[unit]
                        * gate_derivative(
                            g.options.gate_activation,
                            sample(RESET_PRE, time, unit),
                            reset,
                        );
                }
            } else {
                for out in 0..units {
                    let reset = sample(RESET, time, out);
                    let d_recurrent = candidate_pre[out] * reset;
                    reset_pre[out] = candidate_pre[out]
                        * sample(RECURRENT_CANDIDATE, time, out)
                        * gate_derivative(
                            g.options.gate_activation,
                            sample(RESET_PRE, time, out),
                            reset,
                        );
                    for unit in 0..units {
                        carry[unit] += d_recurrent * r[2 * units + out + unit * rows];
                    }
                }
            }
            for (block, derivatives) in [&reset_pre, &update_pre, &candidate_pre]
                .into_iter()
                .enumerate()
            {
                for (out, &d_pre) in derivatives.iter().enumerate() {
                    let row = block * units + out;
                    let d_recurrent = if block == 2 && !before {
                        d_pre * sample(RESET, time, out)
                    } else {
                        d_pre
                    };
                    db[row] += d_pre;
                    if separate_bias {
                        db[row + rows] += d_recurrent;
                    }
                    for channel in 0..g.input_channels {
                        let x_index = g.input_offset(channel, batch, time);
                        let w_index = row + channel * rows;
                        dw[w_index] += d_pre * x[x_index];
                        dx[x_index] += d_pre * w[w_index];
                    }
                    for unit in 0..units {
                        let index = row + unit * rows;
                        let prior = if before && block == 2 {
                            sample(RESET, time, unit) * previous[unit]
                        } else {
                            previous[unit]
                        };
                        dr[index] += d_recurrent * prior;
                        if block != 2 {
                            carry[unit] += d_recurrent * r[index];
                        }
                    }
                }
            }
        }
        for (unit, gradient) in carry.into_iter().enumerate() {
            dh0[g.state_offset(0, unit, batch)] += gradient;
        }
    }
    (dx, dw, dr, db, dh0)
}
