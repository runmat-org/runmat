//! Derive exact coordinate bounds from the already validated original rows.

use super::*;

pub(crate) struct CoordinateEnclosure {
    pub lower: Option<BigRational>,
    pub upper: Option<BigRational>,
}

struct RowFloor {
    known: BigRational,
    missing: u8,
}

impl LinearCertificates<'_, '_> {
    /// One pass in each row orientation. For an original row a*x <= b,
    /// subtract the exact finite minimum of every term except a_j*x_j.
    /// Dividing the remainder by a_j encloses x_j on the appropriate side.
    /// Equality rows have both orientations. Each pass uses only the original
    /// singleton intervals, so the proof does not depend on evaluation order.
    pub(crate) async fn coordinate_enclosure(
        &self,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<Vec<CoordinateEnclosure>> {
        cooperation.pin_allocation_epoch()?;
        cooperation.completed(0).await?;
        let model = self.model;
        let a = model.a;
        let mut enclosure =
            runmat_value::exact_capacity_vec(a.n).map_err(|source| allocation(source, model))?;
        let mut floors =
            runmat_value::exact_capacity_vec(a.m).map_err(|source| allocation(source, model))?;
        for chunk in self.bounds.chunks(1024) {
            enclosure.extend(chunk.iter().map(|bounds| CoordinateEnclosure {
                lower: bounds.lower.clone(),
                upper: bounds.upper.clone(),
            }));
            cooperation.completed(chunk.len() as u64).await?;
        }

        for reverse in [false, true] {
            for start in (0..a.m).step_by(1024) {
                let end = a.m.min(start.saturating_add(1024));
                floors.resize_with(end, || RowFloor {
                    known: BigRational::zero(),
                    missing: 0,
                });
                cooperation.completed((end - start) as u64).await?;
            }
            for column in 0..a.n {
                for entry in a.colptr[column]..a.colptr[column + 1] {
                    let row = a.rowval[entry];
                    if a.nzval[entry] != 0. && (!reverse || self.equalities[row]) {
                        let coefficient = oriented(a.nzval[entry], reverse);
                        let floor = &mut floors[row];
                        match minimum_bound(&self.bounds[column], coefficient) {
                            Some(bound) => floor.known += exact(coefficient) * bound,
                            None => floor.missing = floor.missing.saturating_add(1),
                        }
                    }
                    if entry % 1024 == 1023 {
                        cooperation.completed(1024).await?;
                    }
                }
                cooperation.completed(1).await?;
            }

            for (column, interval) in enclosure.iter_mut().enumerate() {
                for entry in a.colptr[column]..a.colptr[column + 1] {
                    let row = a.rowval[entry];
                    if a.nzval[entry] != 0. && (!reverse || self.equalities[row]) {
                        let coefficient = oriented(a.nzval[entry], reverse);
                        let own = minimum_bound(&self.bounds[column], coefficient);
                        let floor = &floors[row];
                        if floor.missing <= u8::from(own.is_none()) {
                            let mut remainder =
                                exact(oriented(model.b[row], reverse)) - &floor.known;
                            let coefficient = exact(coefficient);
                            if let Some(own) = own {
                                remainder += &coefficient * own;
                            }
                            let upper = coefficient.is_positive();
                            let limit = remainder / coefficient;
                            let slot = if upper {
                                &mut interval.upper
                            } else {
                                &mut interval.lower
                            };
                            if slot.as_ref().is_none_or(|old| {
                                if upper {
                                    &limit < old
                                } else {
                                    &limit > old
                                }
                            }) {
                                *slot = Some(limit);
                            }
                        }
                    }
                    if entry % 1024 == 1023 {
                        cooperation.completed(1024).await?;
                    }
                }
                cooperation.completed(1).await?;
            }
            // Release large exact sums cooperatively before reversing signs.
            while !floors.is_empty() {
                let count = floors.len().min(1024);
                floors.truncate(floors.len() - count);
                cooperation.completed(count as u64).await?;
            }
        }
        cooperation.completed(0).await?;
        Ok(enclosure)
    }
}

fn oriented(value: f64, reverse: bool) -> f64 {
    if reverse {
        -value
    } else {
        value
    }
}

fn exact(value: f64) -> BigRational {
    BigRational::from_float(value).expect("validated finite original row")
}

fn minimum_bound(interval: &Interval, coefficient: f64) -> Option<&BigRational> {
    if coefficient > 0. {
        interval.lower.as_ref()
    } else {
        interval.upper.as_ref()
    }
}
