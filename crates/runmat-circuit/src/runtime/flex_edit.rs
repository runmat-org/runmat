//! The flex commands: regions, their stackups, bends, folding, coverlay, stiffeners and tape.
//!
//! Each command reads the board, changes its construction and returns it whole
//! ([`Construction`]), so one edit writes the statements that changed and Undo takes one step.
//! A command on an item that exists changes that item and leaves the fields it doesn't show
//! (tolerances, exceptions, reliefs) as they were written.

use crate::drawn::points;
use crate::flex::construction::{board_area, polygon_set, wider_than};
use crate::flex::{
    Attach, Bend, CoverWindow, Coverlay, Duty, Finished, FixedAt, FlexDesign, FoldKind, FoldState,
    FoldStep, Folding, Motion, Plate, StackRegion, Stiffener,
};
use crate::geom::poly::{PolySet, Polygon};
use crate::geom::{mm, Coord, Point};
use crate::item_ref::ItemRef;
use crate::layout::{Board, Side};
use crate::stack::{FoilProcess, Material, StackKind, StackLayer, Stackup};
use crate::syntax::board_edit::BoardEdit;
use crate::syntax::layout::words;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

mod covers;
mod form;
mod stack;

pub(crate) use covers::material_word;
use covers::{coverlay, stiffener, window};
pub(crate) use form::delete;
pub(super) use form::form;
use stack::stack;

/// Everything a flex command may change.
#[derive(Clone, Debug, PartialEq)]
pub struct Construction {
    pub stackup: Stackup,
    pub stackups: BTreeMap<String, Stackup>,
    pub regions: Vec<StackRegion>,
    pub flex: FlexDesign,
}

impl Construction {
    fn of(b: &Board) -> Construction {
        Construction {
            stackup: b.stackup.clone(),
            stackups: b.stackups.clone(),
            regions: b.regions.clone(),
            flex: b.flex.clone(),
        }
    }
    pub(crate) fn apply(self, b: &mut Board) {
        b.stackup = self.stackup;
        b.stackups = self.stackups;
        b.regions = self.regions;
        b.flex = self.flex;
    }
}

/// The commands this module runs.
pub const COMMANDS: [&str; 12] = [
    "board.region",
    "board.split-region",
    "board.merge-regions",
    "board.flex-stack",
    "board.bend",
    "board.reverse-bend",
    "board.folding",
    "board.fold-state",
    "board.coverlay",
    "board.coverlay-window",
    "board.stiffener",
    "board.tape",
];

struct Input<'a> {
    board: &'a Board,
    values: &'a Map<String, Value>,
    selection: &'a [String],
    replace: Option<&'a str>,
}

impl Input<'_> {
    fn text(&self, id: &str) -> Option<&str> {
        let t = self.values.get(id)?.as_str()?.trim();
        (!t.is_empty()).then_some(t)
    }
    fn number(&self, id: &str) -> Option<f64> {
        self.values.get(id).and_then(Value::as_f64)
    }
    fn length(&self, id: &str) -> Option<Coord> {
        self.number(id).map(mm)
    }
    fn above_zero(&self, id: &str, what: &str) -> Result<Coord, String> {
        self.length(id)
            .filter(|l| *l > 0)
            .ok_or_else(|| format!("give {what} above zero"))
    }
    fn side(&self) -> Side {
        match self.text("side") {
            Some("bottom") => Side::Bottom,
            _ => Side::Top,
        }
    }
    fn points(&self) -> Vec<Point> {
        points(self.values, self.selection)
    }
    fn outline(&self, what: &str) -> Result<Polygon, String> {
        crate::drawn::polygon(&self.points(), what)
    }
    /// The names of the flex items of `word` in field `field`, else in the selection.
    fn picked(&self, field: &str, word: &str) -> Vec<String> {
        let ids: Vec<String> = match self.values.get(field) {
            Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
            Some(Value::Array(v)) if !v.is_empty() => v
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
            _ => self.selection.to_vec(),
        };
        ids.iter()
            .filter_map(|s| match ItemRef::parse(s) {
                Some(ItemRef::Flex { word: w, name }) if w == word => Some(name),
                None if !s.contains(':') => Some(s.clone()),
                _ => None,
            })
            .collect()
    }
    /// The item of `word` this Edit reopened.
    fn reopened(&self, word: &str) -> Option<String> {
        match ItemRef::parse(self.replace?)? {
            ItemRef::Flex { word: w, name } if w == word => Some(name),
            _ => None,
        }
    }
    /// The item's name: as typed, else the reopened one's, else the first free `<word>_<n>`.
    fn name(&self, word: &str, taken: &[&str]) -> Result<String, String> {
        let old = self.reopened(word);
        let name = match (self.text("name"), &old) {
            (Some(n), _) => n.to_owned(),
            (None, Some(o)) => o.clone(),
            (None, None) => (1..)
                .map(|n| format!("{word}_{n}"))
                .find(|n| !taken.contains(&n.as_str()))
                .expect("a free name"),
        };
        if !runmat_language::json::is_identifier(&name) {
            return Err(format!(
                "`{name}` can't name a {word}: use letters, digits and underscores, starting with a letter"
            ));
        }
        if old.as_deref() != Some(&name) && taken.contains(&name.as_str()) {
            return Err(format!("the board already has a {word} `{name}`"));
        }
        Ok(name)
    }
}

/// The edit `command` makes.
pub(super) fn flex_edit(
    board: &Board,
    command: &'static str,
    values: &Map<String, Value>,
    selection: &[String],
    replace: Option<&str>,
) -> Result<BoardEdit, String> {
    let i = Input {
        board,
        values,
        selection,
        replace,
    };
    let mut c = Construction::of(board);
    match command {
        "board.region" => region(&i, &mut c)?,
        "board.split-region" => split(&i, &mut c)?,
        "board.merge-regions" => merge(&i, &mut c)?,
        "board.flex-stack" => stack(&i, &mut c)?,
        "board.bend" => bend(&i, &mut c)?,
        "board.reverse-bend" => {
            let names = i.picked("bends", words::BEND);
            if names.is_empty() {
                return Err("pick the bends to reverse".into());
            }
            let mut b = board.clone();
            for n in &names {
                if !b.reverse_bend(n) {
                    return Err(format!("the board has no bend `{n}`"));
                }
            }
            c.flex = b.flex;
        }
        "board.folding" => folding(&i, &mut c)?,
        "board.fold-state" => fold_state(&i, &mut c)?,
        "board.coverlay" => coverlay(&i, &mut c)?,
        "board.coverlay-window" => window(&i, &mut c)?,
        "board.stiffener" => stiffener(&i, &mut c, true)?,
        "board.tape" => stiffener(&i, &mut c, false)?,
        other => return Err(format!("`{other}` isn't a flex command")),
    }
    Ok(BoardEdit::Construction {
        command,
        to: Box::new(c),
    })
}

/// Puts `item` where the old one of that name was, or at the end.
fn put<T>(list: &mut Vec<T>, name: Option<&str>, name_of: impl Fn(&T) -> &str, item: T) {
    match list.iter().position(|x| Some(name_of(x)) == name) {
        Some(k) => list[k] = item,
        None => list.push(item),
    }
}

fn one_polygon(set: PolySet, what: &str) -> Result<Polygon, String> {
    match <[Polygon; 1]>::try_from(set.polys) {
        Ok([p]) => Ok(p),
        Err(p) if p.is_empty() => Err(format!("{what} is off the board")),
        Err(p) => Err(format!("{what} comes out in {} pieces", p.len())),
    }
}

fn region(i: &Input, c: &mut Construction) -> Result<(), String> {
    let taken: Vec<&str> = i.board.regions.iter().map(|r| r.name.as_str()).collect();
    let old = i.reopened(words::REGION);
    let name = i.name(words::REGION, &taken)?;
    let stackup = i.text("stackup").ok_or("choose the region's stackup")?;
    if !c.stackups.contains_key(stackup) {
        return Err(if stackup == c.stackup.name {
            format!("`{stackup}` is the board's main stackup, which covers the rest of the board; a region uses another one")
        } else {
            format!("the board has no stackup `{stackup}`; make it with Flex stackup")
        });
    }
    // A region drawn past the board's edge ends at the edge, and at its neighbours.
    let drawn = polygon_set(&i.outline("region")?);
    let mut own = drawn.intersection(&board_area(i.board));
    for r in c.regions.iter().filter(|r| Some(&r.name) != old.as_ref()) {
        own = own.difference(&polygon_set(&r.outline));
    }
    let region = StackRegion {
        name: name.clone(),
        outline: one_polygon(own, "the region")?,
        stackup: stackup.to_owned(),
    };
    selected_by_rule(i.board, "in-region", old.as_deref(), &name)?;
    put(&mut c.regions, old.as_deref(), |r| &r.name, region);
    Ok(())
}

/// Refuses to rename a place that a rule selects by its old name.
fn selected_by_rule(
    board: &Board,
    selector: &str,
    old: Option<&str>,
    new: &str,
) -> Result<(), String> {
    let Some(old) = old.filter(|o| *o != new) else {
        return Ok(());
    };
    let text = format!(":{selector}({old})");
    let uses = |s: &str| s.contains(&text);
    match board
        .rules
        .iter()
        .find(|r| uses(&r.selector) || r.other.as_deref().is_some_and(uses))
    {
        Some(r) => Err(format!(
            "rule `{}` selects `{old}`; change the rule before renaming it",
            r.id
        )),
        None => Ok(()),
    }
}

/// Cuts one region in two along a line through it.
fn split(i: &Input, c: &mut Construction) -> Result<(), String> {
    let names = i.picked("region", words::REGION);
    let [name] = &names[..] else {
        return Err("pick the one region to split".into());
    };
    let k = c
        .regions
        .iter()
        .position(|r| r.name == *name)
        .ok_or_else(|| format!("the board has no region `{name}`"))?;
    let [a, b] = i.points()[..] else {
        return Err("click the two ends of the line to split along".into());
    };
    if a == b {
        return Err("the line's ends coincide".into());
    }
    let area = polygon_set(&c.regions[k].outline);
    let bb = area.bbox();
    let reach = (bb.width() as f64).hypot(bb.height() as f64) * 2.0 + (b - a).len();
    let (dx, dy) = ((b - a).x as f64, (b - a).y as f64);
    let l = dx.hypot(dy);
    let (u, n) = ((dx / l, dy / l), (-dy / l, dx / l));
    let at = |along: f64, across: f64| {
        a + Point::from_f(u.0 * along + n.0 * across, u.1 * along + n.1 * across)
    };
    let half = PolySet::from_rings(vec![vec![
        at(-reach, 0.0),
        at(reach, 0.0),
        at(reach, reach),
        at(-reach, reach),
    ]]);
    let (one, two) = (area.intersection(&half), area.difference(&half));
    if one.is_empty() || two.is_empty() {
        return Err(format!("the line doesn't cross region `{name}`"));
    }
    let taken: Vec<&str> = i.board.regions.iter().map(|r| r.name.as_str()).collect();
    let second = StackRegion {
        name: i.name(words::REGION, &taken)?,
        outline: one_polygon(two, "one side of the line")?,
        stackup: c.regions[k].stackup.clone(),
    };
    c.regions[k].outline = one_polygon(one, "one side of the line")?;
    c.regions.insert(k + 1, second);
    Ok(())
}

fn merge(i: &Input, c: &mut Construction) -> Result<(), String> {
    let names = i.picked("regions", words::REGION);
    if names.len() < 2 {
        return Err("pick two or more regions to merge".into());
    }
    let parts: Vec<StackRegion> = names
        .iter()
        .map(|n| {
            let r = c.regions.iter().find(|r| r.name == *n).cloned();
            r.ok_or_else(|| format!("the board has no region `{n}`"))
        })
        .collect::<Result<_, _>>()?;
    if let Some(r) = parts.iter().find(|r| r.stackup != parts[0].stackup) {
        return Err(format!(
            "`{}` uses stackup `{}` and `{}` uses `{}`; give them one stackup first",
            parts[0].name, parts[0].stackup, r.name, r.stackup
        ));
    }
    let rings = parts.iter().flat_map(|r| polygon_set(&r.outline).rings());
    let whole = PolySet::from_rings(rings.collect());
    if whole.polys.len() != 1 {
        return Err("the regions don't touch, so they can't be one region".into());
    }
    let outline = one_polygon(whole, "the merged region")?;
    c.regions.retain(|r| !names[1..].contains(&r.name));
    let first = c.regions.iter_mut().find(|r| r.name == names[0]);
    first.expect("found above").outline = outline;
    Ok(())
}

/// The bend line through two clicks, carried to the edges of the board it crosses there.
fn across_board(board: &Board, a: Point, b: Point) -> Result<(Point, Point), String> {
    let (dx, dy) = ((b - a).x as f64, (b - a).y as f64);
    let l = dx.hypot(dy);
    let (u, mid) = (
        (dx / l, dy / l),
        Point::new((a.x + b.x) / 2, (a.y + b.y) / 2),
    );
    if board.outline.contains(mid) == Some(false) {
        return Err("draw the bend line across the board".into());
    }
    // Where the line leaves the board on each side of its middle.
    let mut ends = [f64::NEG_INFINITY, f64::INFINITY];
    for r in board.outline.rings() {
        for k in 0..r.len() {
            let (p, q) = (r[k] - mid, r[(k + 1) % r.len()] - mid);
            let along = |v: Point| v.x as f64 * u.0 + v.y as f64 * u.1;
            let across = |v: Point| v.y as f64 * u.0 - v.x as f64 * u.1;
            let (cp, cq) = (across(p), across(q));
            if (cp > 0.0) == (cq > 0.0) {
                continue;
            }
            let t = along(p) + (along(q) - along(p)) * cp / (cp - cq);
            if t <= 0.0 {
                ends[0] = ends[0].max(t);
            } else {
                ends[1] = ends[1].min(t);
            }
        }
    }
    if !ends.iter().all(|e| e.is_finite()) {
        return Err("draw the bend line across the board".into());
    }
    let at = |t: f64| mid + Point::from_f(u.0 * t, u.1 * t);
    Ok((at(ends[0]), at(ends[1])))
}

fn bend(i: &Input, c: &mut Construction) -> Result<(), String> {
    let taken: Vec<&str> = i.board.flex.bends.iter().map(|b| b.name.as_str()).collect();
    let old = i.reopened(words::BEND);
    let name = i.name(words::BEND, &taken)?;
    let [a, b] = i.points()[..] else {
        return Err("click the two ends of the bend line".into());
    };
    if a == b {
        return Err("the bend line's ends coincide".into());
    }
    let (a, b) = across_board(i.board, a, b)?;
    let angle = i.number("angle").unwrap_or(90.0).abs();
    if !(angle > 0.0 && angle <= 180.0) {
        return Err("a bend turns more than 0° and up to 180°".into());
    }
    let down = i.text("direction") == Some("bottom");
    let before = old.as_deref().and_then(|n| i.board.bend(n));
    let duty = match i.text("duty") {
        Some("repeated") => {
            let kept = match before.and_then(|b| b.duty.as_ref()) {
                Some(Duty::Repeated(m)) => Some(m),
                _ => None,
            };
            let cycles = i.number("cycles").filter(|n| *n >= 1.0);
            let full = if down { -angle } else { angle };
            let same = before.is_some_and(|b| b.angle == full);
            Duty::Repeated(Motion {
                from: kept.filter(|_| same).map_or(0.0, |m| m.from),
                to: kept.filter(|_| same).map_or(full, |m| m.to),
                cycles: cycles.ok_or("give the number of cycles the bend is flexed in service")?
                    as u64,
                travel: kept.map_or(0, |m| m.travel),
                temperature: kept.and_then(|m| m.temperature),
            })
        }
        _ => Duty::Install,
    };
    let bend = Bend {
        name: name.clone(),
        a,
        b,
        radius: i.above_zero("radius", "an inside radius")?,
        angle: if down { -angle } else { angle },
        keepout: i.length("keepout").unwrap_or(0).max(0),
        neutral: before.and_then(|b| b.neutral),
        duty: Some(duty),
        exception: before.and_then(|b| b.exception.clone()),
    };
    selected_by_rule(i.board, "in-bend", old.as_deref(), &name)?;
    put(&mut c.flex.bends, old.as_deref(), |b| &b.name, bend);
    if let Some(old) = &old {
        rename_bend(&mut c.flex, old, &name);
    } else if let Some(f) = c.flex.folding.as_mut().filter(|f| !f.steps.is_empty()) {
        // A written order takes the new bend as its last step.
        f.steps.push(FoldStep {
            name: None,
            bends: vec![name],
        });
    }
    Ok(())
}

fn rename_bend(f: &mut FlexDesign, old: &str, new: &str) {
    let steps = f.folding.iter_mut().flat_map(|f| &mut f.steps);
    let in_steps = steps.flat_map(|s| &mut s.bends);
    let in_states = f.states.iter_mut().flat_map(|s| s.angles.iter_mut());
    for n in in_steps.chain(in_states.map(|(n, _)| n)) {
        if n == old {
            *n = new.to_owned();
        }
    }
}

/// `first + second, third` → steps of bends.
fn folding(i: &Input, c: &mut Construction) -> Result<(), String> {
    let fixed = i
        .text("fixed")
        .map(str::to_owned)
        .or_else(|| {
            let v = i.values.get("fixed")?.as_array()?;
            v.first()?.as_str().map(str::to_owned)
        })
        .or_else(|| i.selection.first().cloned())
        .ok_or("pick the part of the board that stays still")?;
    let fixed = match ItemRef::parse(&fixed) {
        Some(ItemRef::Point { x_mm, y_mm }) => FixedAt::Point(Point::mm(x_mm, y_mm)),
        r => {
            let name = r
                .and_then(|r| r.component().map(str::to_owned))
                .unwrap_or(fixed);
            if i.board.footprint_by_ref(&name).is_none() {
                return Err(format!("{name} is not on the board"));
            }
            FixedAt::Footprint(name)
        }
    };
    let before = c.flex.folding.take();
    let steps = match i.text("order") {
        None => Vec::new(),
        Some(t) => t
            .split(',')
            .map(|s| {
                let bends: Vec<String> = s.split('+').map(|b| b.trim().to_owned()).collect();
                if let Some(b) = bends.iter().find(|b| i.board.bend(b).is_none()) {
                    return Err(format!("the board has no bend `{b}`"));
                }
                // A step keeps its name while it folds the same bends.
                let same = before
                    .iter()
                    .flat_map(|f| &f.steps)
                    .find(|s| s.bends == bends);
                Ok(FoldStep {
                    name: same.and_then(|s| s.name.clone()),
                    bends,
                })
            })
            .collect::<Result<_, String>>()?,
    };
    c.flex.folding = Some(Folding { fixed, steps });
    Ok(())
}

/// `first = 45, second = 0` → a pose.
fn fold_state(i: &Input, c: &mut Construction) -> Result<(), String> {
    let taken: Vec<&str> = i
        .board
        .flex
        .states
        .iter()
        .map(|b| b.name.as_str())
        .collect();
    let old = i.reopened(words::FOLD_STATE);
    let name = i.name(words::FOLD_STATE, &taken)?;
    let kind = i.text("kind").unwrap_or("service");
    let kind = FoldKind::WORDS
        .iter()
        .find(|(_, w)| *w == kind)
        .map(|(k, _)| *k)
        .ok_or_else(|| format!("`{kind}` isn't a kind of fold state"))?;
    let mut angles = Vec::new();
    for part in i.text("angles").into_iter().flat_map(|t| t.split(',')) {
        let (b, a) = part
            .split_once('=')
            .ok_or("write each angle as `bend = degrees`, separated by commas")?;
        let b = b.trim();
        if i.board.bend(b).is_none() {
            return Err(format!("the board has no bend `{b}`"));
        }
        let a = a
            .trim()
            .trim_end_matches("deg")
            .trim_end_matches('°')
            .trim();
        let a: f64 = a
            .parse()
            .map_err(|_| format!("`{a}` isn't an angle in degrees"))?;
        angles.push((b.to_owned(), a));
    }
    let state = FoldState { name, kind, angles };
    put(&mut c.flex.states, old.as_deref(), |s| &s.name, state);
    Ok(())
}
