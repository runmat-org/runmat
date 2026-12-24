use runmat_types::{
    CapabilitySet, EffectSet, ProgramPointId, ProgramSpan, RegionValueId, ValueFact,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssignmentFact {
    Unassigned,
    MaybeAssigned,
    DefinitelyAssigned,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramLocalFact {
    pub value: RegionValueId,
    pub assignment: AssignmentFact,
    pub fact: Option<ValueFact>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramPointFacts {
    pub point: ProgramPointId,
    pub span: ProgramSpan,
    pub locals: Vec<ProgramLocalFact>,
    pub effects: EffectSet,
    pub capabilities: CapabilitySet,
}

impl ProgramPointFacts {
    pub fn local(&self, value: RegionValueId) -> Option<&ProgramLocalFact> {
        self.locals
            .binary_search_by_key(&value, |fact| fact.value)
            .ok()
            .map(|index| &self.locals[index])
    }

    pub(crate) fn local_fact_vector(&self, local_count: usize) -> Vec<Option<ValueFact>> {
        let mut values = vec![None; local_count];
        for local in &self.locals {
            if local.value.function != self.point.function {
                continue;
            }
            if let Ok(index) = usize::try_from(local.value.local) {
                if let Some(slot) = values.get_mut(index) {
                    *slot = local.fact.clone();
                }
            }
        }
        values
    }
}

/// Wire form of [`AnalysisStore::program_points`](super::AnalysisStore).
///
/// Every program point records a fact for every local of its function, so a
/// plain encoding grows with points x locals and repeats the same few value
/// facts thousands of times (a 100-line script produced 32 MB). The wire form
/// stores each distinct fact once in `facts`, in first-use order, and each
/// changed local as `[function, local, assignment, fact index or null]`.
/// Schema 11 records one marker per slot when successive points in a
/// function have equal widths. The marker count bounds the number of
/// decoded slots. A function or width change starts a complete row.
pub(crate) mod wire {
    use super::{AssignmentFact, ProgramLocalFact, ProgramPointFacts};
    use runmat_types::{
        CapabilitySet, EffectSet, ProgramFunctionId, ProgramPointId, ProgramSpan, RegionValueId,
        ValueFact,
    };
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::HashMap;

    // Schema 10 shortens the assignment repeated for each local at each
    // program point. Accept schema 9 names so admission can report stale data.
    #[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    enum WireAssignment {
        #[serde(rename = "u", alias = "unassigned")]
        Unassigned,
        #[serde(rename = "m", alias = "maybe_assigned")]
        Maybe,
        #[serde(rename = "d", alias = "definitely_assigned")]
        Definite,
    }

    type WireLocal = (ProgramFunctionId, u32, WireAssignment, Option<u32>);

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct WirePoint {
        point: ProgramPointId,
        span: ProgramSpan,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        changes: Option<String>,
        locals: Vec<WireLocal>,
        effects: EffectSet,
        capabilities: CapabilitySet,
    }

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct WireTable {
        facts: Vec<ValueFact>,
        points: Vec<WirePoint>,
    }

    pub(crate) fn serialize<S: Serializer>(
        points: &[ProgramPointFacts],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut facts: Vec<ValueFact> = Vec::new();
        let mut by_text: HashMap<String, u32> = HashMap::new();
        // Consecutive points usually carry the same fact for a local.
        let mut last: HashMap<RegionValueId, u32> = HashMap::new();
        let mut intern = |value: RegionValueId, fact: &ValueFact| -> Result<u32, S::Error> {
            if let Some(&index) = last.get(&value) {
                if facts[index as usize] == *fact {
                    return Ok(index);
                }
            }
            let text = serde_json::to_string(fact).map_err(serde::ser::Error::custom)?;
            let index = match by_text.get(&text) {
                Some(&index) => index,
                None => {
                    let index = u32::try_from(facts.len())
                        .map_err(|_| serde::ser::Error::custom("too many program-point facts"))?;
                    facts.push(fact.clone());
                    by_text.insert(text, index);
                    index
                }
            };
            last.insert(value, index);
            Ok(index)
        };
        let mut wire_points = Vec::with_capacity(points.len());
        let mut previous: Option<&ProgramPointFacts> = None;
        for point in points {
            let base = previous.filter(|row| {
                row.point.function == point.point.function
                    && row.locals.len() == point.locals.len()
                    && !row.locals.is_empty()
            });
            let mut changes = base.map(|_| String::with_capacity(point.locals.len()));
            let mut locals = Vec::new();
            for (slot, local) in point.locals.iter().enumerate() {
                if let (Some(row), Some(markers)) = (base, changes.as_mut()) {
                    if row.locals[slot] == *local {
                        markers.push('0');
                        continue;
                    }
                    markers.push('1');
                }
                let fact = match &local.fact {
                    Some(fact) => Some(intern(local.value, fact)?),
                    None => None,
                };
                locals.push((
                    local.value.function,
                    local.value.local,
                    match local.assignment {
                        AssignmentFact::Unassigned => WireAssignment::Unassigned,
                        AssignmentFact::MaybeAssigned => WireAssignment::Maybe,
                        AssignmentFact::DefinitelyAssigned => WireAssignment::Definite,
                    },
                    fact,
                ));
            }
            previous = Some(point);
            wire_points.push(WirePoint {
                changes,
                point: point.point,
                span: point.span,
                locals,
                effects: point.effects.clone(),
                capabilities: point.capabilities.clone(),
            });
        }
        WireTable {
            facts,
            points: wire_points,
        }
        .serialize(serializer)
    }

    /// Stores written before schema 9 used a plain list. They still decode,
    /// so admission reports their stale revision instead of a parse error.
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum WireForm {
        Table(WireTable),
        Plain(Vec<ProgramPointFacts>),
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<ProgramPointFacts>, D::Error> {
        let table = match WireForm::deserialize(deserializer)? {
            WireForm::Table(table) => table,
            WireForm::Plain(points) => return Ok(points),
        };
        let mut row = Vec::new();
        let mut function = None;
        table
            .points
            .into_iter()
            .map(|point| {
                if let Some(changes) = point.changes {
                    if changes.is_empty()
                        || changes.len() != row.len()
                        || function != Some(point.point.function)
                    {
                        return Err(serde::de::Error::custom(
                            "invalid program-point change base",
                        ));
                    }
                    let mut updates = point.locals.into_iter();
                    for (marker, slot) in changes.bytes().zip(&mut row) {
                        match marker {
                            b'0' => {}
                            b'1' => {
                                *slot = updates.next().ok_or_else(|| {
                                    serde::de::Error::custom("missing program-point update")
                                })?
                            }
                            _ => {
                                return Err(serde::de::Error::custom(
                                    "invalid program-point marker",
                                ))
                            }
                        }
                    }
                    if updates.next().is_some() {
                        return Err(serde::de::Error::custom("unexpected program-point update"));
                    }
                } else {
                    row = point.locals;
                }
                function = Some(point.point.function);
                let locals = row
                    .iter()
                    .copied()
                    .map(|(function, local, assignment, fact)| {
                        let fact = match fact {
                            Some(index) => {
                                Some(table.facts.get(index as usize).cloned().ok_or_else(|| {
                                    serde::de::Error::custom(
                                        "program-point fact index is out of range",
                                    )
                                })?)
                            }
                            None => None,
                        };
                        Ok(ProgramLocalFact {
                            value: RegionValueId { function, local },
                            assignment: match assignment {
                                WireAssignment::Unassigned => AssignmentFact::Unassigned,
                                WireAssignment::Maybe => AssignmentFact::MaybeAssigned,
                                WireAssignment::Definite => AssignmentFact::DefinitelyAssigned,
                            },
                            fact,
                        })
                    })
                    .collect::<Result<Vec<_>, D::Error>>()?;
                Ok(ProgramPointFacts {
                    point: point.point,
                    span: point.span,
                    locals,
                    effects: point.effects,
                    capabilities: point.capabilities,
                })
            })
            .collect()
    }
}
