//! Coverlay, its windows, stiffeners and tape.

use super::*;

pub(super) fn coverlay(i: &Input, c: &mut Construction) -> Result<(), String> {
    let taken: Vec<&str> = i
        .board
        .flex
        .coverlays
        .iter()
        .map(|b| b.name.as_str())
        .collect();
    let old = i.reopened(words::COVERLAY);
    let name = i.name(words::COVERLAY, &taken)?;
    let before = i
        .board
        .flex
        .coverlays
        .iter()
        .find(|v| Some(&v.name) == old.as_ref());
    let v = Coverlay {
        name,
        side: i.side(),
        outline: match i.points().is_empty() {
            true => None,
            false => Some(i.outline("coverlay")?),
        },
        overlap: i.length("overlap").unwrap_or(0).max(0),
        windows: before.map_or_else(Vec::new, |v| v.windows.clone()),
        pad_windows: i.length("pad_windows"),
    };
    put(&mut c.flex.coverlays, old.as_deref(), |v| &v.name, v);
    Ok(())
}

/// Opens the coverlay of a side over an area. A side with no coverlay statement gets one that
/// covers its flexible regions.
pub(super) fn window(i: &Input, c: &mut Construction) -> Result<(), String> {
    let side = i.side();
    let window = CoverWindow {
        outline: i.outline("window")?,
        exposure: i.length("exposure").unwrap_or(0).max(0),
        exposure_length: i.length("exposure_length").unwrap_or(0).max(0),
    };
    let has_film = std::iter::once(&c.stackup)
        .chain(c.stackups.values())
        .any(|s| !s.cover(side).is_empty());
    if !has_film {
        return Err("no stackup has a coverlay on that side".into());
    }
    let at = polygon_set(&window.outline);
    let over = |v: &Coverlay| {
        v.outline
            .as_ref()
            .is_none_or(|o| wider_than(&polygon_set(o).intersection(&at), 1_000))
    };
    match c
        .flex
        .coverlays
        .iter_mut()
        .find(|v| v.side == side && over(v))
    {
        Some(v) => v.windows.push(window),
        None => {
            let word = if side == Side::Top { "top" } else { "bottom" };
            let free = |n: &String| c.flex.coverlays.iter().all(|v| v.name != *n);
            let name = std::iter::once(word.to_owned())
                .chain((2..).map(|k| format!("{word}_{k}")))
                .find(free)
                .expect("a free name");
            c.flex.coverlays.push(Coverlay {
                name,
                side,
                outline: None,
                overlap: 0,
                windows: vec![window],
                pad_windows: None,
            });
        }
    }
    Ok(())
}

pub(super) fn stiffener_materials() -> [(&'static str, Material); 3] {
    [
        ("polyimide", Material::polyimide()),
        ("fr4", Material::fr4()),
        ("stainless_steel", Material::stainless_steel()),
    ]
}

/// The command's word for a plate's material, or `None` for one the layout writes out.
pub(super) fn stiffener_word(m: &Material) -> Option<&'static str> {
    stiffener_materials()
        .into_iter()
        .find(|(_, x)| x == m)
        .map(|(w, _)| w)
}

/// The word a stiffener row carries for a plate's material: the command's, else its name.
pub(crate) fn material_word(m: &Material) -> String {
    stiffener_word(m).map_or_else(|| m.name.clone(), str::to_owned)
}

pub(super) fn stiffener(i: &Input, c: &mut Construction, plate: bool) -> Result<(), String> {
    let word = if plate { words::STIFFENER } else { words::TAPE };
    let all = &i.board.flex.stiffeners;
    let taken: Vec<&str> = all.iter().map(|b| b.name.as_str()).collect();
    let old = i.reopened(word);
    let name = i.name(word, &taken)?;
    let before = all.iter().find(|v| Some(&v.name) == old.as_ref());
    let mut outline = i.outline(word)?;
    // Reliefs drawn in the file stay with the plate they clear.
    if let Some(b) = before {
        outline.holes = b.outline.holes.clone();
    }
    let sensitive = !plate || i.text("attach") == Some("psa");
    let kept = before
        .map(|b| &b.attach)
        .filter(|a| a.pressure_sensitive == sensitive);
    let glue = if plate { "adhesive" } else { "thickness" };
    let attach = Attach {
        pressure_sensitive: sensitive,
        material: kept.map_or_else(
            || match sensitive {
                true => Material::psa(),
                false => Material::acrylic_adhesive(),
            },
            |a| a.material.clone(),
        ),
        thickness: i.above_zero(glue, "the adhesive a thickness")?,
        tolerance: kept.map_or(0, |a| a.tolerance),
        outline: kept.and_then(|a| a.outline.clone()),
    };
    let word = i.text("material").unwrap_or("polyimide");
    let material = stiffener_materials()
        .into_iter()
        .find(|(w, _)| *w == word)
        .map(|(_, m)| m)
        .ok_or_else(|| format!("`{word}` isn't a stiffener material"))?;
    let held = before.and_then(|b| b.plate.as_ref());
    // A material the layout writes out in full isn't in the list, so it stays.
    let material = match held {
        Some(p) if stiffener_word(&p.material).is_none() => p.material.clone(),
        _ => material,
    };
    let s = Stiffener {
        name,
        side: i.side(),
        outline,
        plate: match plate {
            true => Some(Plate {
                material,
                thickness: i.above_zero("thickness", "the plate a thickness")?,
                tolerance: held.map_or(0, |p| p.tolerance),
            }),
            false => None,
        },
        attach,
        finished: match i.length("finished").filter(|t| *t > 0) {
            Some(thickness) => Some(Finished {
                thickness,
                tolerance: i.length("finished_tolerance").unwrap_or(mm(0.03)).max(0),
            }),
            None => None,
        },
    };
    put(&mut c.flex.stiffeners, old.as_deref(), |s| &s.name, s);
    Ok(())
}
