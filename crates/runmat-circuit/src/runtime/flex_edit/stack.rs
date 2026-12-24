//! The flex stackup a command makes.

use super::*;

/// A flex stackup of one or two foils on a polyimide base, with coverlay.
pub(super) fn stack(i: &Input, c: &mut Construction) -> Result<(), String> {
    let main = i.text("use") == Some("board");
    let names = c.stackup.copper_names();
    let two = i.text("construction") == Some("two_layer");
    let foils: Vec<String> = match i.text("foils") {
        Some(t) => t.split(',').map(|s| s.trim().to_owned()).collect(),
        None if main && two => vec!["F.Cu".into(), "B.Cu".into()],
        None if main => vec!["F.Cu".into()],
        // The middle foils run on into a tail.
        None => {
            let n = if two { 2 } else { 1 };
            let from = names.len().saturating_sub(n) / 2;
            names[from..(from + n).min(names.len())].to_vec()
        }
    };
    if foils.len() != if two { 2 } else { 1 } {
        return Err(format!(
            "this construction has {}",
            if two {
                "two foils; name both"
            } else {
                "one foil"
            }
        ));
    }
    if !main {
        if let Some(f) = foils.iter().find(|f| !names.contains(f)) {
            return Err(format!(
                "the board's main stackup has no foil `{f}`; its foils are {}",
                names.join(", ")
            ));
        }
    }
    let base = i.length("base").unwrap_or(mm(0.025));
    let copper = i.length("copper").unwrap_or(mm(0.018));
    let film = i.length("film").unwrap_or(mm(0.0125));
    let glue = i.length("adhesive").unwrap_or(mm(0.015));
    if base <= 0 || copper <= 0 || film < 0 || glue < 0 {
        return Err("give each layer a thickness above zero, or no coverlay with 0".into());
    }
    let process = match i.text("foil") {
        Some("electrodeposited") => FoilProcess::Electrodeposited,
        _ => FoilProcess::Rolled,
    };
    let foil = |name: &str| {
        // A foil shared with the main stackup is one sheet: its base copper is the same there.
        let shared = c.stackup.layers.iter().find(|l| !main && l.name == name);
        let mut l = match shared {
            Some(l) => {
                let mut l = l.clone();
                l.thickness = l.base_thickness();
                l.foil.plating = 0;
                l
            }
            None => StackLayer::new(
                name,
                StackKind::Copper {
                    weight_oz: copper as f64 / mm(0.035) as f64,
                },
                copper,
                Material::copper(),
            ),
        };
        if shared.is_none() {
            l.foil.process = Some(process);
        }
        l
    };
    let cover = |side: &str, outer_first: bool| {
        if film == 0 {
            return Vec::new();
        }
        let mut v = vec![StackLayer::new(
            &format!("{side}.Coverlay"),
            StackKind::Coverlay,
            film,
            Material::polyimide(),
        )];
        if glue > 0 {
            v.push(StackLayer::new(
                &format!("{side}.Coverlay adhesive"),
                StackKind::Dielectric {
                    role: crate::stack::DielectricRole::Adhesive,
                },
                glue,
                Material::acrylic_adhesive(),
            ));
        }
        if !outer_first {
            v.reverse();
        }
        v
    };
    let mut layers = cover("F", true);
    layers.push(foil(&foils[0]));
    // Two foils that both run on from the main stackup keep the spacing they have there.
    let core = StackLayer::new(
        "base",
        StackKind::Dielectric {
            role: crate::stack::DielectricRole::Core,
        },
        base,
        Material::polyimide(),
    );
    let position = |n: &str| c.stackup.layers.iter().position(|l| l.name == n);
    match (two && !main).then(|| (position(&foils[0]), position(&foils[1]))) {
        Some((Some(a), Some(b))) if a < b => {
            layers.extend(c.stackup.layers[a + 1..b].iter().cloned())
        }
        Some(_) => return Err("name the two foils from the top down".into()),
        None => layers.push(core),
    }
    if two {
        layers.push(foil(&foils[1]));
        layers.extend(cover("B", false));
    }
    let taken: Vec<&str> = c
        .stackups
        .keys()
        .map(String::as_str)
        .chain([c.stackup.name.as_str()])
        .collect();
    let old = i.reopened(words::STACKUP);
    if main {
        if !c.regions.is_empty() || !c.stackups.is_empty() {
            return Err("the board has regions with their own stackups; make this a region's stackup instead".into());
        }
        let last = foils.len() as crate::layer_set::CopperIndex;
        let b = i.board;
        let beyond = b.tracks.values().any(|t| t.layer >= last)
            || b.vias.values().any(|v| v.to >= last)
            || b.zones
                .values()
                .any(|z| z.layers.iter().any(|l| *l >= last));
        if beyond {
            return Err("the board has copper on foils this construction doesn't have; move or delete it first".into());
        }
        c.stackup.layers = layers;
        c.stackup.flexible = true;
        c.stackup.lamination.clear();
        return Ok(());
    }
    if old.as_deref() == Some(&c.stackup.name) {
        return Err("this is the board's main stackup; use Layer stack to change it".into());
    }
    let name = i.name(words::STACKUP, &taken)?;
    let mut s = c.stackup.clone();
    s.name = name.clone();
    s.layers = layers;
    s.flexible = true;
    s.lamination.clear();
    if let Some(old) = old {
        c.stackups.remove(&old);
        for r in c.regions.iter_mut().filter(|r| r.stackup == old) {
            r.stackup = name.clone();
        }
    }
    c.stackups.insert(name, s);
    Ok(())
}
