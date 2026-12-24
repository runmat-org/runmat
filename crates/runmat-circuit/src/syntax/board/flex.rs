//! Reading and printing what a layout says about flexing: bends, folding, coverlay,
//! stiffeners, tape and flex limits ([`crate::flex`]).
//!
//! ```text
//! bend side_key = { from = [2, 0] mm, to = [2, 5] mm, radius = 1.5 mm, angle = 90 deg, duty = install }
//! bend hinge = { from = [9, 0] mm, to = [9, 5] mm, radius = 25 mm, angle = -90 deg, duty = repeated, motion = { from = -90 deg, to = 0 deg, cycles = 100000 } }
//! folding = { fixed = J1, steps = [[side_key], [hinge]] }
//! fold_state open = { kind = service, angles = { hinge = 0 deg } }
//! coverlay top = { side = top, windows = [{ outline = [[…]] mm, exposure = 0.5 mm, exposure_length = 3 mm }], pad_windows = 0.1 mm }
//! stiffener backing = { side = bottom, outline = [[…]] mm, material = polyimide, thickness = 0.2 mm, attach = { kind = bonded, material = acrylic_adhesive, thickness = 0.025 mm }, finished = { thickness = 0.3 mm, tolerance = 0.03 mm } }
//! tape mount = { side = bottom, outline = [[…]] mm, material = psa, thickness = 0.05 mm }
//! flex_limits = { install_two_layer = 6, bend_setback = 0.4 mm }
//! ```

use super::*;
use crate::flex::limits::{definition, LimitUnit, FLEX_LIMITS};
use crate::flex::Subject;
use crate::geom::Coord;
use runmat_language::json::quote;

const CODE: &str = "circuit.board.flex";

/// The statements this module reads.
pub(super) const FLEX_WORDS: [&str; 7] = [
    words::BEND,
    words::FOLDING,
    words::FOLD_STATE,
    words::COVERLAY,
    words::STIFFENER,
    words::TAPE,
    words::FLEX_LIMITS,
];

/// A length of zero or more, or above zero.
fn at_least_zero(v: &Val) -> Read<Coord> {
    let l = len(v)?;
    if l < 0 {
        return Err(diagnostic(
            CODE,
            v.span,
            "expected a length of zero or more",
        ));
    }
    Ok(l)
}

fn above_zero(v: &Val) -> Read<Coord> {
    let l = len(v)?;
    if l <= 0 {
        return Err(diagnostic(CODE, v.span, "expected a length above zero"));
    }
    Ok(l)
}

/// Reads one flex statement into `flex`.
pub(super) fn read_flex(flex: &mut FlexDesign, h: &Head, path: &str) -> Read<()> {
    let v = need_value(h)?;
    match h.word.as_str() {
        words::BEND => {
            let bend = read_bend(need_name(h)?, v)?;
            flex.bends.push(bend);
        }
        words::FOLDING => flex.folding = Some(read_folding(v)?),
        words::FOLD_STATE => {
            let state = read_state(need_name(h)?, v)?;
            flex.states.push(state);
        }
        words::COVERLAY => {
            let cover = read_coverlay(need_name(h)?, v)?;
            flex.coverlays.push(cover);
        }
        words::STIFFENER => {
            let s = read_stiffener(need_name(h)?, v)?;
            flex.stiffeners.push(s);
        }
        words::TAPE => {
            let t = read_tape(need_name(h)?, v)?;
            flex.stiffeners.push(t);
        }
        _ => flex.limits = read_limits(v, path)?,
    }
    Ok(())
}

fn read_bend(name: String, v: &Val) -> Read<Bend> {
    let mut f = Fields::of(v, "bend")?;
    let (a, b) = (point(f.need("from")?)?, point(f.need("to")?)?);
    if a == b {
        return Err(diagnostic(
            CODE,
            v.span,
            format!("bend `{name}` has a line of zero length"),
        ));
    }
    let radius = above_zero(f.need("radius")?)?;
    let av = f.need("angle")?;
    let degrees = angle(av)?;
    if degrees == 0.0 || !(-180.0..=180.0).contains(&degrees) {
        return Err(diagnostic(
            CODE,
            av.span,
            "a bend folds up to 180° either way, and not zero",
        ));
    }
    let duty = match f.get("duty") {
        None => None,
        Some(d) => Some(match text(d)?.as_str() {
            "install" => Duty::Install,
            "repeated" => Duty::Repeated(read_motion(f.need("motion")?)?),
            other => {
                return Err(diagnostic(
                    CODE,
                    d.span,
                    format!("`{other}` is not a duty; expected install or repeated"),
                ))
            }
        }),
    };
    let bend = Bend {
        name,
        a,
        b,
        radius,
        angle: degrees,
        keepout: f.or("keepout", 0, at_least_zero)?,
        neutral: f.opt("neutral", at_least_zero)?,
        duty,
        exception: f.opt("exception", |v| {
            let mut f = Fields::of(v, "bend exception")?;
            let e = BendException {
                radius: above_zero(f.need("radius")?)?,
                reference: text(f.need("reference")?)?,
            };
            f.finish()?;
            Ok(e)
        })?,
    };
    f.finish()?;
    Ok(bend)
}

fn read_motion(v: &Val) -> Read<Motion> {
    let mut f = Fields::of(v, "motion")?;
    let cv = f.need("cycles")?;
    let cycles = u64::try_from(whole(cv)?).ok().filter(|n| *n > 0);
    let m = Motion {
        from: angle(f.need("from")?)?,
        to: angle(f.need("to")?)?,
        cycles: cycles
            .ok_or_else(|| diagnostic(CODE, cv.span, "expected a number of cycles above zero"))?,
        travel: f.or("travel", 0, at_least_zero)?,
        temperature: f.opt("temperature", temperatures)?,
    };
    f.finish()?;
    Ok(m)
}

fn read_folding(v: &Val) -> Read<Folding> {
    let mut f = Fields::of(v, "folding")?;
    let fv = f.need("fixed")?;
    let fixed = match &fv.v {
        V::List(_) => FixedAt::Point(point(fv)?),
        _ => FixedAt::Footprint(text(fv)?),
    };
    let steps = f.or("steps", Vec::new(), |v| {
        list(v)?
            .iter()
            .map(|s| match &s.v {
                V::List(_) => Ok(FoldStep {
                    name: None,
                    bends: texts(s)?,
                }),
                _ => {
                    let mut f = Fields::of(s, "folding step")?;
                    let step = FoldStep {
                        name: f.opt("name", text)?,
                        bends: texts(f.need("bends")?)?,
                    };
                    f.finish()?;
                    Ok(step)
                }
            })
            .collect()
    })?;
    f.finish()?;
    Ok(Folding { fixed, steps })
}

fn read_state(name: String, v: &Val) -> Read<FoldState> {
    let mut f = Fields::of(v, "fold state")?;
    let kv = f.need("kind")?;
    let word = text(kv)?;
    let kind = FoldKind::WORDS
        .iter()
        .find(|(_, w)| *w == word)
        .map(|(k, _)| *k)
        .ok_or_else(|| {
            diagnostic(
                CODE,
                kv.span,
                format!("`{word}` is not a kind of fold state; expected flat, assembly or service"),
            )
        })?;
    let angles = f.or("angles", Vec::new(), |v| {
        let mut f = Fields::of(v, "angles")?;
        f.rest()
            .into_iter()
            .map(|(bend, a)| Ok((bend.to_owned(), angle(a)?)))
            .collect()
    })?;
    f.finish()?;
    Ok(FoldState { name, kind, angles })
}

fn read_coverlay(name: String, v: &Val) -> Read<Coverlay> {
    let mut f = Fields::of(v, "coverlay")?;
    let c = Coverlay {
        name,
        side: side_of(f.need("side")?)?,
        outline: outline_opt(&mut f)?,
        overlap: f.or("overlap", 0, at_least_zero)?,
        windows: f.or("windows", Vec::new(), |v| {
            list(v)?
                .iter()
                .map(|w| {
                    let mut f = Fields::of(w, "window")?;
                    let w = CoverWindow {
                        outline: polygon(&mut f)?,
                        exposure: f.or("exposure", 0, at_least_zero)?,
                        exposure_length: f.or("exposure_length", 0, at_least_zero)?,
                    };
                    f.finish()?;
                    Ok(w)
                })
                .collect()
        })?,
        pad_windows: f.opt("pad_windows", len)?,
    };
    f.finish()?;
    Ok(c)
}

fn outline_opt(f: &mut Fields) -> Read<Option<Polygon>> {
    if f.get(words::OUTLINE).is_none() {
        return Ok(None);
    }
    polygon(f).map(Some)
}

fn read_finished(v: &Val) -> Read<Finished> {
    let mut f = Fields::of(v, "finished thickness")?;
    let t = Finished {
        thickness: above_zero(f.need("thickness")?)?,
        tolerance: f.or("tolerance", 0, at_least_zero)?,
    };
    f.finish()?;
    Ok(t)
}

fn read_stiffener(name: String, v: &Val) -> Read<Stiffener> {
    let mut f = Fields::of(v, "stiffener")?;
    let s = Stiffener {
        name,
        side: side_of(f.need("side")?)?,
        outline: polygon(&mut f)?,
        plate: Some(Plate {
            material: read_material(f.need("material")?)?,
            thickness: above_zero(f.need("thickness")?)?,
            tolerance: f.or("tolerance", 0, at_least_zero)?,
        }),
        attach: {
            let mut f = Fields::of(f.need("attach")?, "stiffener attachment")?;
            let kv = f.need("kind")?;
            let a = Attach {
                pressure_sensitive: match text(kv)?.as_str() {
                    "bonded" => false,
                    "psa" => true,
                    other => {
                        return Err(diagnostic(
                            CODE,
                            kv.span,
                            format!("`{other}` is not an attachment; expected bonded or psa"),
                        ))
                    }
                },
                material: read_material(f.need("material")?)?,
                thickness: above_zero(f.need("thickness")?)?,
                tolerance: f.or("tolerance", 0, at_least_zero)?,
                outline: outline_opt(&mut f)?,
            };
            f.finish()?;
            a
        },
        finished: f.opt("finished", read_finished)?,
    };
    f.finish()?;
    Ok(s)
}

fn read_tape(name: String, v: &Val) -> Read<Stiffener> {
    let mut f = Fields::of(v, "tape")?;
    let s = Stiffener {
        name,
        side: side_of(f.need("side")?)?,
        outline: polygon(&mut f)?,
        plate: None,
        attach: Attach {
            pressure_sensitive: true,
            material: read_material(f.need("material")?)?,
            thickness: above_zero(f.need("thickness")?)?,
            tolerance: f.or("tolerance", 0, at_least_zero)?,
            outline: None,
        },
        finished: f.opt("finished", read_finished)?,
    };
    f.finish()?;
    Ok(s)
}

fn read_limits(v: &Val, path: &str) -> Read<FlexLimits> {
    let mut f = Fields::of(v, "flex_limits")?;
    let mut out = FlexLimits::default();
    for (key, val) in f.rest() {
        let Some(d) = definition(key) else {
            let keys = FLEX_LIMITS.map(|d| d.key).join(", ");
            return Err(diagnostic(
                CODE,
                val.span,
                format!("`{key}` is not a flex limit; expected {keys}"),
            ));
        };
        let value = match d.unit {
            LimitUnit::Length => {
                at_least_zero(val).map_err(|d| crate::syntax::values::named(d, key))? as f64
            }
            LimitUnit::Ratio => num(val)?,
        };
        if d.unit == LimitUnit::Ratio && value <= 0.0 {
            return Err(diagnostic(
                CODE,
                val.span,
                format!("`{key}` is a multiple of the thickness, above zero"),
            ));
        }
        let at = runmat_rules::SourceKey::new(path, val.span.start as u32, val.span.end as u32);
        out.set(key, value, at);
    }
    Ok(out)
}

/// The site of the statement a construction fault is about.
pub(super) fn subject_site(board: &Board, subject: Subject) -> Option<String> {
    let (word, name) = crate::flex::names::written(board, subject)?;
    if name.is_empty() {
        return Some(word.to_owned());
    }
    Some(match crate::flex::names::repeats(board, subject) {
        0 => format!("{word}.{name}"),
        n => format!("{word}.{name}~{}", n + 1),
    })
}

fn stiffener_word(s: &Stiffener) -> &'static str {
    if s.plate.is_some() {
        words::STIFFENER
    } else {
        words::TAPE
    }
}

/// Every flex statement in print order: its group, word, name and text.
pub(super) fn flex_statements(
    flex: &FlexDesign,
) -> Vec<(Group, &'static str, Option<&str>, String)> {
    let mut out = Vec::new();
    let mut named = |word: &'static str, name, r: Rec| {
        let text = format!("{word} {} = {}", name_text(name), r.text());
        out.push((Group::Flex, word, Some(name), text));
    };
    for b in &flex.bends {
        named(words::BEND, &b.name, bend_text(b));
    }
    for s in &flex.states {
        let mut r = Rec::new();
        r.put("kind", s.kind.word());
        if !s.angles.is_empty() {
            let mut a = Rec::new();
            for (bend, degrees) in &s.angles {
                a.put(bend, deg_text(*degrees));
            }
            r.put("angles", a.text());
        }
        named(words::FOLD_STATE, &s.name, r);
    }
    for c in &flex.coverlays {
        named(words::COVERLAY, &c.name, coverlay_text(c));
    }
    for s in &flex.stiffeners {
        named(stiffener_word(s), &s.name, stiffener_text(s));
    }
    if let Some(f) = &flex.folding {
        let mut r = Rec::new();
        match &f.fixed {
            FixedAt::Footprint(d) => r.put("fixed", name_text(d)),
            FixedAt::Point(p) => r.pt("fixed", *p),
        };
        if !f.steps.is_empty() {
            let steps: Vec<String> = f.steps.iter().map(step_text).collect();
            r.put("steps", format!("[{}]", steps.join(", ")));
        }
        let text = format!("{} = {}", words::FOLDING, r.text());
        out.push((Group::Flex, words::FOLDING, None, text));
    }
    if !flex.limits.is_empty() {
        let mut r = Rec::new();
        for d in &FLEX_LIMITS {
            if let Some(v) = flex.limits.written(d.key) {
                match d.unit {
                    LimitUnit::Length => r.len(d.key, v.round() as Coord),
                    LimitUnit::Ratio => r.put(d.key, f64_text(v)),
                };
            }
        }
        let text = format!("{} = {}", words::FLEX_LIMITS, r.text());
        out.push((Group::Flex, words::FLEX_LIMITS, None, text));
    }
    out
}

fn step_text(s: &FoldStep) -> String {
    let bends: Vec<String> = s.bends.iter().map(|b| name_text(b)).collect();
    let bends = format!("[{}]", bends.join(", "));
    match &s.name {
        None => bends,
        Some(n) => {
            let mut r = Rec::new();
            r.put("name", name_text(n)).put("bends", bends);
            r.text()
        }
    }
}

fn bend_text(b: &Bend) -> Rec {
    let mut r = Rec::new();
    r.pt("from", b.a)
        .pt("to", b.b)
        .len("radius", b.radius)
        .put("angle", deg_text(b.angle));
    if b.keepout != 0 {
        r.len("keepout", b.keepout);
    }
    if let Some(n) = b.neutral {
        r.len("neutral", n);
    }
    match &b.duty {
        None => {}
        Some(Duty::Install) => {
            r.put("duty", "install");
        }
        Some(Duty::Repeated(m)) => {
            let mut x = Rec::new();
            x.put("from", deg_text(m.from))
                .put("to", deg_text(m.to))
                .put("cycles", m.cycles.to_string());
            if m.travel != 0 {
                x.len("travel", m.travel);
            }
            if let Some(t) = m.temperature {
                x.put("temperature", temperatures_text(t));
            }
            r.put("duty", "repeated").put("motion", x.text());
        }
    }
    if let Some(e) = &b.exception {
        let mut x = Rec::new();
        x.len("radius", e.radius)
            .put("reference", quote(&e.reference));
        r.put("exception", x.text());
    }
    r
}

fn coverlay_text(c: &Coverlay) -> Rec {
    let mut r = Rec::new();
    r.put("side", side_name(c.side));
    if let Some(p) = &c.outline {
        polygon_fields(&mut r, p);
    }
    if c.overlap != 0 {
        r.len("overlap", c.overlap);
    }
    if let Some(g) = c.pad_windows {
        r.len("pad_windows", g);
    }
    if !c.windows.is_empty() {
        let windows: Vec<String> = c
            .windows
            .iter()
            .map(|w| {
                let mut x = Rec::new();
                polygon_fields(&mut x, &w.outline);
                if w.exposure != 0 {
                    x.len("exposure", w.exposure);
                }
                if w.exposure_length != 0 {
                    x.len("exposure_length", w.exposure_length);
                }
                x.text()
            })
            .collect();
        r.put("windows", format!("[{}]", windows.join(", ")));
    }
    r
}

fn thick(r: &mut Rec, material: &Material, thickness: Coord, tolerance: Coord) {
    r.put("material", material_text(material))
        .len("thickness", thickness);
    if tolerance != 0 {
        r.len("tolerance", tolerance);
    }
}

fn stiffener_text(s: &Stiffener) -> Rec {
    let mut r = Rec::new();
    r.put("side", side_name(s.side));
    polygon_fields(&mut r, &s.outline);
    let a = &s.attach;
    if let Some(p) = &s.plate {
        thick(&mut r, &p.material, p.thickness, p.tolerance);
        let mut x = Rec::new();
        let kind = if a.pressure_sensitive {
            "psa"
        } else {
            "bonded"
        };
        x.put("kind", kind);
        thick(&mut x, &a.material, a.thickness, a.tolerance);
        if let Some(p) = &a.outline {
            polygon_fields(&mut x, p);
        }
        r.put("attach", x.text());
    } else {
        thick(&mut r, &a.material, a.thickness, a.tolerance);
    }
    if let Some(f) = s.finished {
        let mut x = Rec::new();
        x.len("thickness", f.thickness);
        if f.tolerance != 0 {
            x.len("tolerance", f.tolerance);
        }
        r.put("finished", x.text());
    }
    r
}
