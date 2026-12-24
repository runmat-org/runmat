//! Deleting flex items, and the values each one reopens its command with.

use super::*;

/// Removes flex statements, by word and name. A stackup a region uses stays, and a deleted
/// bend leaves the folding order and the fold states.
pub(crate) fn delete(b: &mut Board, items: &[(&str, String)]) -> Result<(), String> {
    // Regions first, so a stackup deleted with its last region is no longer used.
    let mut items: Vec<_> = items.to_vec();
    items.sort_by_key(|(w, _)| *w == words::STACKUP);
    for (word, name) in &items {
        let f = &mut b.flex;
        let gone = |before: usize, after: usize| before != after;
        let n = match *word {
            words::REGION => {
                let n = b.regions.len();
                b.regions.retain(|r| r.name != *name);
                gone(n, b.regions.len())
            }
            words::STACKUP => {
                if *name == b.stackup.name {
                    return Err(format!("`{name}` is the board's main stackup"));
                }
                if let Some(r) = b.regions.iter().find(|r| r.stackup == *name) {
                    return Err(format!("region `{}` uses stackup `{name}`", r.name));
                }
                b.stackups.remove(name).is_some()
            }
            words::BEND => {
                let n = f.bends.len();
                f.bends.retain(|r| r.name != *name);
                for s in f.folding.iter_mut().flat_map(|f| &mut f.steps) {
                    s.bends.retain(|b| b != name);
                }
                if let Some(g) = &mut f.folding {
                    g.steps.retain(|s| !s.bends.is_empty());
                }
                for s in &mut f.states {
                    s.angles.retain(|(b, _)| b != name);
                }
                gone(n, f.bends.len())
            }
            words::FOLDING => f.folding.take().is_some(),
            words::FOLD_STATE => {
                let n = f.states.len();
                f.states.retain(|r| r.name != *name);
                gone(n, f.states.len())
            }
            words::COVERLAY => {
                let n = f.coverlays.len();
                f.coverlays.retain(|r| r.name != *name);
                gone(n, f.coverlays.len())
            }
            _ => {
                let n = f.stiffeners.len();
                f.stiffeners.retain(|r| r.name != *name);
                gone(n, f.stiffeners.len())
            }
        };
        if !n {
            return Err(format!("the board has no {word} `{name}`"));
        }
    }
    Ok(())
}

/// The command that changes a flex item and the values it reopens with.
pub(crate) fn form(
    f: &crate::index::flex::FlexIndex,
    word: &str,
    name: &str,
    out: &mut Map<String, Value>,
) -> Option<&'static str> {
    use serde_json::json;
    let corners = |rings: &[Vec<crate::display::Xy>]| -> Value {
        let ring = rings.first().map_or(&[][..], |r| &r[..]);
        let ring = match ring {
            [first, rest @ .., last] if first == last && !rest.is_empty() => {
                &ring[..ring.len() - 1]
            }
            all => all,
        };
        ring.iter()
            .map(|[x, y]| json!(crate::drawn::point_id(*x, *y)))
            .collect()
    };
    let mut set = |k: &str, v: Value| {
        if !v.is_null() {
            out.insert(k.to_owned(), v);
        }
    };
    if word != words::FOLDING {
        set("name", json!(name));
    }
    Some(match word {
        words::REGION => {
            let r = f.regions.iter().find(|r| r.name == name)?;
            set("stackup", json!(r.stackup));
            set("points", corners(&r.rings));
            "board.region"
        }
        words::BEND => {
            let b = f.bends.iter().find(|b| b.name == name)?;
            set("points", corners(&[vec![b.a, b.b]]));
            set("radius", json!(b.radius_mm));
            set("angle", json!(b.angle.abs()));
            set(
                "direction",
                json!(if b.angle < 0.0 { "bottom" } else { "top" }),
            );
            set("duty", json!(b.duty));
            set("cycles", json!(b.cycles));
            if b.keepout_mm > 0.0 {
                set("keepout", json!(b.keepout_mm));
            }
            "board.bend"
        }
        words::FOLDING => {
            let g = f.folding.as_ref()?;
            set("fixed", json!(g.fixed));
            let steps: Vec<String> = g.steps.iter().map(|s| s.join(" + ")).collect();
            if !steps.is_empty() {
                set("order", json!(steps.join(", ")));
            }
            "board.folding"
        }
        words::FOLD_STATE => {
            let s = f.states.iter().find(|s| s.name == name)?;
            set("kind", json!(s.kind));
            let angles: Vec<String> = s.angles.iter().map(|(b, a)| format!("{b} = {a}")).collect();
            if !angles.is_empty() {
                set("angles", json!(angles.join(", ")));
            }
            "board.fold-state"
        }
        words::COVERLAY => {
            let v = f.coverlays.iter().find(|v| v.name == name)?;
            set("side", json!(v.side));
            if !v.written.is_empty() {
                set("points", corners(&v.written));
            }
            set("overlap", json!(v.overlap_mm));
            set("pad_windows", json!(v.pad_windows_mm));
            "board.coverlay"
        }
        words::STIFFENER | words::TAPE => {
            let s = f.stiffeners.iter().find(|s| s.name == name)?;
            set("side", json!(s.side));
            set("points", corners(&s.rings));
            if s.tape {
                set("thickness", json!(s.adhesive_mm));
                return Some("board.tape");
            }
            set("material", json!(s.material));
            set("thickness", json!(s.thickness_mm));
            set("adhesive", json!(s.adhesive_mm));
            let held = if s.pressure_sensitive {
                "psa"
            } else {
                "bonded"
            };
            set("attach", json!(held));
            set("finished", json!(s.finished_mm));
            set("finished_tolerance", json!(s.finished_tolerance_mm));
            "board.stiffener"
        }
        _ => return None,
    })
}
