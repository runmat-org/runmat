//! Printing a board as `.circuit.layout` text.

use super::super::layout::{print_sync, SyncSection};
use super::*;
use crate::geom::poly::Polygon;
use crate::library::Package;
use runmat_language::document::UseItem;
use runmat_language::json::INDENT;
use runmat_rules::{SourceKey, SourceOrder};
use std::collections::BTreeMap;

/* ------------------------------------------------------------------------------------------------
 * Printing
 * --------------------------------------------------------------------------------------------- */

pub(super) fn net_head(board: &Board, word: &str, net: Option<NetId>) -> String {
    match net {
        Some(n) => format!("{word} {} =", name_text(board.net_name(n))),
        None => format!("{word} ="),
    }
}

pub(super) fn polygon_fields(r: &mut Rec, p: &Polygon) {
    r.put(words::OUTLINE, ring_text(&p.outer));
    if !p.holes.is_empty() {
        r.put("holes", rings_text(&p.holes));
    }
}

/// The package key each footprint prints: its package name, or `<name>#<n>` when another
/// footprint uses a different package of the same name.
pub(super) fn package_keys(board: &Board) -> (BTreeMap<ItemId, String>, Vec<(String, Package)>) {
    let mut keys = BTreeMap::new();
    let mut defined: Vec<(String, Package)> = Vec::new();
    for f in board.footprints.values() {
        let p = &f.package;
        let key = match defined.iter().find(|(_, x)| x.name == p.name && x == p) {
            Some((k, _)) => k.clone(),
            None => {
                let taken = |k: &str| defined.iter().any(|(x, _)| x == k);
                let mut key = p.name.clone();
                let mut n = 1;
                while taken(&key) {
                    n += 1;
                    key = format!("{}#{n}", p.name);
                }
                defined.push((key.clone(), p.clone()));
                key
            }
        };
        keys.insert(f.id, key);
    }
    (keys, defined)
}

pub(super) fn stackup_text(s: &Stackup) -> String {
    let inner = INDENT.repeat(2);
    let mut out = format!("{} {} {{\n", words::STACKUP, name_text(&s.name));
    if !s.finish.is_empty() {
        out.push_str(&format!(
            "{inner}{} = {}\n",
            words::FINISH,
            name_text(&s.finish)
        ));
    }
    if s.flexible {
        out.push_str(&format!("{inner}{} = true\n", words::FLEXIBLE));
    }
    if !s.lamination.is_empty() {
        let presses: Vec<String> = s
            .lamination
            .iter()
            .map(|p| {
                let names: Vec<String> = p.iter().map(|n| name_text(n)).collect();
                format!("[{}]", names.join(", "))
            })
            .collect();
        out.push_str(&format!(
            "{inner}{} = [{}]\n",
            words::LAMINATION,
            presses.join(", ")
        ));
    }
    for l in &s.layers {
        let mut r = Rec::new();
        match l.kind {
            StackKind::Copper { weight_oz } => {
                r.put("kind", "copper");
                r.len("thickness", l.thickness);
                r.put("weight", f64_text(weight_oz));
            }
            StackKind::Dielectric { role } => {
                r.put("kind", role.word()).len("thickness", l.thickness);
            }
            StackKind::Coverlay => {
                r.put("kind", "coverlay").len("thickness", l.thickness);
            }
            StackKind::SolderMask => {
                r.put("kind", "mask").len("thickness", l.thickness);
            }
            StackKind::Silkscreen => {
                r.put("kind", "silk").len("thickness", l.thickness);
            }
            StackKind::Paste => {
                r.put("kind", "paste").len("thickness", l.thickness);
            }
        }
        layer_fields(&mut r, l);
        r.put("material", material_text(&l.material));
        out.push_str(&format!(
            "{inner}{} {} = {}\n",
            words::LAYER,
            name_text(&l.name),
            r.text()
        ));
    }
    out.push_str(INDENT);
    out.push('}');
    out
}

/// Every statement of a board, in print order, with its site.
pub fn statements(board: &Board) -> Vec<Printed> {
    statements_where(board, &|_| true)
}

/// [`statements`], with the text of only the items `want` names: the others carry their
/// group, site and item with empty text.
pub fn statements_where(board: &Board, want: &dyn Fn(ItemId) -> bool) -> Vec<Printed> {
    let mut out: Vec<Printed> = Vec::new();
    let mut sites = Sites::default();
    let layers = Layers::of(&board.stackup);
    let mut push_in = |group: Group,
                       site: String,
                       text: String,
                       item: Option<ItemId>,
                       route: Option<RouteKey>| {
        out.push(Printed {
            group,
            site,
            text,
            item,
            route,
        })
    };
    macro_rules! push {
        ($group:expr, $site:expr, $text:expr, $item:expr $(,)?) => {
            push_in($group, $site, $text, $item, None)
        };
    }
    for s in std::iter::once(&board.stackup).chain(board.stackups.values()) {
        push!(
            Group::Stackup,
            sites.named(words::STACKUP, &s.name),
            stackup_text(s),
            None,
        );
    }
    for r in &board.regions {
        let mut rec = Rec::new();
        rec.put(words::STACKUP, name_text(&r.stackup));
        polygon_fields(&mut rec, &r.outline);
        push!(
            Group::Region,
            sites.named(words::REGION, &r.name),
            format!("{} {} = {}", words::REGION, name_text(&r.name), rec.text()),
            None,
        );
    }
    for (group, word, name, text) in flex_statements(&board.flex) {
        let site = match name {
            Some(name) => sites.named(word, name),
            None => word.to_owned(),
        };
        push!(group, site, text, None);
    }
    if !board.outline.outer.is_empty() {
        push!(
            Group::Outline,
            "outline".into(),
            format!("{} = {}", words::OUTLINE, ring_text(&board.outline.outer)),
            None,
        );
    }
    for hole in &board.outline.holes {
        push!(
            Group::Outline,
            sites.indexed(words::CUTOUT),
            format!("{} = {}", words::CUTOUT, ring_text(hole)),
            None,
        );
    }
    {
        // A capability set is written by name, with only the keys that differ from it.
        let mut l = board.limits.clone();
        let mut set = l.capability.map(|c| c.limits());
        let mut r = Rec::new();
        if let Some(c) = l.capability {
            r.put(CAPABILITY, c.word());
        }
        let base: Vec<Option<crate::geom::Coord>> = match set.as_mut() {
            Some(set) => limit_fields(set).into_iter().map(|v| Some(*v)).collect(),
            None => vec![None; LIMIT_KEYS.len()],
        };
        for ((key, field), base) in LIMIT_KEYS.iter().zip(limit_fields(&mut l)).zip(base) {
            if base != Some(*field) {
                r.len(key, *field);
            }
        }
        push!(
            Group::Limits,
            "limits".into(),
            format!("{} = {}", words::LIMITS, r.text()),
            None,
        );
    }
    if let Some(settings) = &board.fabrication {
        push!(
            Group::Limits,
            words::FABRICATION.into(),
            format!("{} = {}", words::FABRICATION, fabrication_text(settings)),
            None,
        );
    }
    for (class, c) in &board.net_class_rules {
        let mut r = Rec::new();
        for (k, v) in &c.decls {
            r.put(k, rule_value_text(v));
        }
        push!(
            Group::NetClass,
            sites.named(words::NET_CLASS, class),
            format!("{} {} = {}", words::NET_CLASS, name_text(class), r.text()),
            None,
        );
    }
    for rule in &board.rules {
        let mut r = Rec::new();
        match &rule.other {
            None => r.put("select", name_text(&rule.selector)),
            Some(o) => r.put(
                "between",
                format!("[{}, {}]", name_text(&rule.selector), name_text(o)),
            ),
        };
        if rule.priority != 0 {
            r.put("priority", rule.priority.to_string());
        }
        for (k, v) in &rule.decls {
            r.put(k, rule_value_text(v));
        }
        push!(
            Group::Rule,
            sites.named(words::RULE, &rule.id),
            format!("{} {} = {}", words::RULE, name_text(&rule.id), r.text()),
            None,
        );
    }
    for n in &board.nets {
        let text = match &n.class {
            Some(c) => format!("{} {} : {}", words::NET, name_text(&n.name), name_text(c)),
            None => format!("{} {}", words::NET, name_text(&n.name)),
        };
        push!(Group::Net, sites.named(words::NET, &n.name), text, None);
    }
    for room in &board.rooms {
        let mut r = Rec::new();
        polygon_fields(&mut r, &room.outline);
        if !room.members.is_empty() {
            let m: Vec<String> = room.members.iter().map(|m| name_text(m)).collect();
            r.put("members", format!("[{}]", m.join(", ")));
        }
        push!(
            Group::Room,
            sites.named(words::ROOM, &room.name),
            format!("{} {} = {}", words::ROOM, name_text(&room.name), r.text()),
            None,
        );
    }
    let (keys, packages) = package_keys(board);
    for f in board.footprints.values() {
        if !want(f.id) {
            let site = sites.named(words::FOOTPRINT, &f.reference);
            push!(Group::Footprint, site, String::new(), Some(f.id));
            continue;
        }
        let mut r = Rec::new();
        r.put(words::PACKAGE, name_text(&keys[&f.id]))
            .pt("at", f.at);
        if f.rotation != 0.0 {
            r.put("rotation", deg_text(f.rotation));
        }
        if f.side != Side::Top {
            r.put("side", side_name(f.side));
        }
        if let Some(l) = f.land {
            r.put("land", layers.copper_text(l));
        }
        r.flag("locked", f.locked);
        if !f.value.is_empty() {
            r.put("value", name_text(&f.value));
        }
        if !f.fitted {
            r.put("fitted", "false");
        }
        if !f.pad_nets.is_empty() {
            let mut pads = Rec::new();
            for (pad, net) in &f.pad_nets {
                pads.put(pad, name_text(board.net_name(*net)));
            }
            r.put("pads", pads.text());
        }
        if !f.properties.is_empty() {
            let mut props = Rec::new();
            for (k, v) in &f.properties {
                props.put(k, name_text(v));
            }
            r.put("properties", props.text());
        }
        push!(
            Group::Footprint,
            sites.named(words::FOOTPRINT, &f.reference),
            format!(
                "{} {} = {}",
                words::FOOTPRINT,
                name_text(&f.reference),
                r.text()
            ),
            Some(f.id),
        );
    }
    for fid in board.fiducials.values() {
        if !want(fid.id) {
            let site = sites.named(words::FIDUCIAL, &fid.name);
            push!(Group::Fiducial, site, String::new(), Some(fid.id));
            continue;
        }
        let mut r = Rec::new();
        r.pt("at", fid.at);
        if fid.side != Side::Top {
            r.put("side", side_name(fid.side));
        }
        r.len("diameter", fid.diameter)
            .len("opening", fid.opening)
            .flag("locked", fid.locked);
        push!(
            Group::Fiducial,
            sites.named(words::FIDUCIAL, &fid.name),
            format!(
                "{} {} = {}",
                words::FIDUCIAL,
                name_text(&fid.name),
                r.text()
            ),
            Some(fid.id),
        );
    }
    for route in routes(board) {
        let net = route.net.map(|n| board.net_name(n).to_owned());
        for id in &route.tracks {
            let t = &board.tracks[id];
            let word = match t.geom {
                TrackGeom::Segment { .. } => words::TRACK,
                TrackGeom::Arc { .. } => words::ARC,
            };
            let key = RouteKey {
                net: net.clone(),
                list: RouteList::Tracks,
            };
            let text = if want(t.id) {
                track_text(&layers, t)
            } else {
                String::new()
            };
            push_in(
                Group::Copper,
                sites.indexed(word),
                text,
                Some(t.id),
                Some(key),
            );
        }
        for id in &route.vias {
            let v = &board.vias[id];
            let key = RouteKey {
                net: net.clone(),
                list: RouteList::Vias,
            };
            let text = if want(v.id) {
                via_text(&layers, v, board.copper_count())
            } else {
                String::new()
            };
            push_in(
                Group::Via,
                sites.indexed(words::VIA),
                text,
                Some(v.id),
                Some(key),
            );
        }
    }
    for z in board.zones.values() {
        if !want(z.id) {
            push!(
                Group::Pour,
                sites.indexed(words::POUR),
                String::new(),
                Some(z.id),
            );
            continue;
        }
        let d = Zone::new(z.id, "", None, Vec::new(), Polygon::default());
        let mut r = Rec::new();
        r.put("id", z.id.0.to_string());
        if !z.name.is_empty() {
            r.put("name", name_text(&z.name));
        }
        let l: Vec<String> = z.layers.iter().map(|l| layers.copper_text(*l)).collect();
        r.put("layers", format!("[{}]", l.join(", ")));
        polygon_fields(&mut r, &z.outline);
        if z.priority != 0 {
            r.put("priority", z.priority.to_string());
        }
        if let Some(c) = z.clearance {
            r.len("clearance", c);
        }
        if z.min_width != d.min_width {
            r.len("min_width", z.min_width);
        }
        if z.connect != d.connect {
            r.put("connect", connect_name(z.connect));
        }
        if z.thermal_gap != d.thermal_gap {
            r.len("thermal_gap", z.thermal_gap);
        }
        if z.spoke_width != d.spoke_width {
            r.len("spoke_width", z.spoke_width);
        }
        if z.islands != d.islands {
            r.put("islands", islands_text(z.islands));
        }
        r.flag("locked", z.locked);
        push!(
            Group::Pour,
            sites.indexed(words::POUR),
            format!("{} {}", net_head(board, words::POUR, z.net), r.text()),
            Some(z.id),
        );
    }
    for k in board.keepouts.values() {
        if !want(k.id) {
            push!(
                Group::Keepout,
                sites.indexed(words::KEEPOUT),
                String::new(),
                Some(k.id),
            );
            continue;
        }
        let mut r = Rec::new();
        r.put("id", k.id.0.to_string());
        polygon_fields(&mut r, &k.outline);
        if !k.layers.is_empty() {
            let l: Vec<String> = k.layers.iter().map(|l| layers.copper_text(*l)).collect();
            r.put("layers", format!("[{}]", l.join(", ")));
        }
        r.flag("tracks", k.rules.tracks)
            .flag("vias", k.rules.vias)
            .flag("pads", k.rules.pads)
            .flag("pours", k.rules.pours)
            .flag("footprints", k.rules.footprints);
        if let Some(h) = k.rules.max_height {
            r.len("max_height", h);
        }
        let head = if k.name.is_empty() {
            format!("{} =", words::KEEPOUT)
        } else {
            format!("{} {} =", words::KEEPOUT, name_text(&k.name))
        };
        push!(
            Group::Keepout,
            sites.indexed(words::KEEPOUT),
            format!("{head} {}", r.text()),
            Some(k.id),
        );
    }
    for t in board.texts.values() {
        if !want(t.id) {
            push!(
                Group::Text,
                sites.indexed(words::TEXT),
                String::new(),
                Some(t.id),
            );
            continue;
        }
        let mut r = Rec::new();
        r.put("id", t.id.0.to_string())
            .put("layer", layers.layer_text(t.layer))
            .pt("at", t.at)
            .len("size", t.size)
            .len("thickness", t.thickness);
        if t.angle != 0.0 {
            r.put("angle", deg_text(t.angle));
        }
        r.flag("mirrored", t.mirrored);
        push!(
            Group::Text,
            sites.indexed(words::TEXT),
            format!(
                "{} {} = {}",
                words::TEXT,
                runmat_language::json::quote(&t.text),
                r.text()
            ),
            Some(t.id),
        );
    }
    for g in board.graphics.values() {
        if !want(g.id) {
            push!(
                Group::Graphic,
                sites.indexed(words::GRAPHIC),
                String::new(),
                Some(g.id),
            );
            continue;
        }
        let mut r = Rec::new();
        r.put("id", g.id.0.to_string())
            .put("layer", layers.layer_text(g.layer));
        let (kind, text) = graphic_text(&g.graphic, r);
        push!(
            Group::Graphic,
            sites.indexed(words::GRAPHIC),
            format!("{} {kind} = {text}", words::GRAPHIC),
            Some(g.id),
        );
    }
    for d in board.dimensions.values() {
        if !want(d.id) {
            push!(
                Group::Dimension,
                sites.indexed(words::DIMENSION),
                String::new(),
                Some(d.id),
            );
            continue;
        }
        let mut r = Rec::new();
        r.put("id", d.id.0.to_string())
            .put("layer", layers.layer_text(d.layer))
            .pt("from", d.a)
            .pt("to", d.b);
        if d.offset != 0 {
            r.len("offset", d.offset);
        }
        if d.precision != 2 {
            r.put("precision", d.precision.to_string());
        }
        push!(
            Group::Dimension,
            sites.indexed(words::DIMENSION),
            format!("{} = {}", words::DIMENSION, r.text()),
            Some(d.id),
        );
    }
    for (key, p) in &packages {
        push!(
            Group::Package,
            sites.named(words::PACKAGE, key),
            package_text(key, p),
            None,
        );
    }
    let section = SyncSection::of(board);
    if section != SyncSection::default() {
        push!(Group::Sync, "sync".into(), print_sync(&section, 1), None);
    }
    out
}

/// The file's head: its import lines.
pub fn print_head(uses: &[UseItem]) -> String {
    let mut out = String::new();
    for line in runmat_language::document::print_imports(uses) {
        out.push_str(&line);
        out.push('\n');
    }
    if !uses.is_empty() {
        out.push('\n');
    }
    out
}

/// The layout's `circuit = <name>` field: the local name of the circuit it imports (its first
/// named import).
pub fn circuit_line(uses: &[UseItem]) -> Option<String> {
    let u = uses.iter().find(|u| u.symbol.is_some())?;
    let name = u
        .alias
        .clone()
        .or_else(|| u.symbol.as_ref().map(|(_, n)| n.clone()))?;
    Some(format!("{} = {}", words::CIRCUIT, name_text(&name)))
}

/// A board as a whole `.circuit.layout` file.
pub fn print_board(board: &Board, uses: &[UseItem]) -> String {
    let printed = statements(board);
    let size: usize = printed.iter().map(|p| p.text.len() + 6).sum();
    let mut out = String::with_capacity(size + 64);
    out.push_str(&print_head(uses));
    out.push_str(&format!(
        "{} {} {{\n",
        words::LAYOUT,
        name_text(&board.name)
    ));
    if let Some(line) = circuit_line(uses) {
        out.push_str(INDENT);
        out.push_str(&line);
        out.push('\n');
    }
    let mut k = 0;
    while k < printed.len() {
        let p = &printed[k];
        out.push_str(INDENT);
        match &p.route {
            None => {
                out.push_str(&p.text);
                k += 1;
            }
            Some(key) => {
                let n = printed[k..]
                    .iter()
                    .take_while(|q| q.route.as_ref().is_some_and(|r| r.net == key.net))
                    .count();
                let elements: Vec<(RouteList, &str)> = printed[k..k + n]
                    .iter()
                    .map(|q| {
                        (
                            q.route.as_ref().expect("a route element").list,
                            q.text.as_str(),
                        )
                    })
                    .collect();
                out.push_str(&route_text(key.net.as_deref(), &elements));
                k += n;
            }
        }
        out.push('\n');
    }
    out.push_str("}\n");
    out
}

/// A track's record in its route.
fn track_text(layers: &Layers, t: &Track) -> String {
    let mut r = Rec::new();
    r.put("id", t.id.0.to_string())
        .put("layer", layers.copper_text(t.layer))
        .len("width", t.width);
    match t.geom {
        TrackGeom::Segment { a, b } => {
            r.pt("from", a).pt("to", b);
        }
        TrackGeom::Arc { start, mid, end } => {
            r.pt("from", start).pt("mid", mid).pt("to", end);
        }
    }
    r.flag("locked", t.locked);
    r.text()
}

/// A via's record in its route; `copper` is the board's count of copper layers.
fn via_text(layers: &Layers, v: &Via, copper: CopperIndex) -> String {
    let mut r = Rec::new();
    r.put("id", v.id.0.to_string())
        .pt("at", v.at)
        .len("size", v.diameter)
        .len("drill", v.drill);
    if v.from != 0 || v.to + 1 != copper {
        r.put(
            "layers",
            format!(
                "[{}, {}]",
                layers.copper_text(v.from),
                layers.copper_text(v.to)
            ),
        );
    }
    r.flag("micro", v.micro);
    if !v.tented {
        r.put("tented", "false");
    }
    r.flag("locked", v.locked);
    r.text()
}

/// One net's tracks and vias, in print order.
pub(super) struct Route {
    pub(super) net: Option<NetId>,
    pub(super) tracks: Vec<ItemId>,
    pub(super) vias: Vec<ItemId>,
}

/// A board's routes, in the order of their nets' declarations, the net-less route last: one
/// per net that has copper. Tracks and vias keep id order. The order doesn't depend on ids, so
/// an edit that replaces a net's copper leaves its route in place.
pub(super) fn routes(board: &Board) -> Vec<Route> {
    let mut by_net: BTreeMap<(bool, Option<NetId>), Route> = BTreeMap::new();
    let copper = board
        .tracks
        .values()
        .map(|t| (t.net, t.id, RouteList::Tracks))
        .chain(board.vias.values().map(|v| (v.net, v.id, RouteList::Vias)));
    for (net, id, list) in copper {
        let route = by_net.entry((net.is_none(), net)).or_insert_with(|| Route {
            net,
            tracks: Vec::new(),
            vias: Vec::new(),
        });
        match list {
            RouteList::Tracks => route.tracks.push(id),
            RouteList::Vias => route.vias.push(id),
        }
    }
    by_net.into_values().collect()
}

/// The text a route prints: `route <net> = {`, its lists with one record per line, and `}`;
/// the first line unindented and the rest indented for a layout block. `elements` are its
/// records, each with its list, tracks before vias.
pub fn route_text(net: Option<&str>, elements: &[(RouteList, &str)]) -> String {
    let mut out = match net {
        Some(n) => format!("{} {} = {{\n", words::ROUTE, name_text(n)),
        None => format!("{} = {{\n", words::ROUTE),
    };
    for list in [RouteList::Tracks, RouteList::Vias] {
        let records: Vec<&str> = elements
            .iter()
            .filter(|(l, _)| *l == list)
            .map(|(_, t)| *t)
            .collect();
        if records.is_empty() {
            continue;
        }
        out.push_str(&list_text(list, &records));
        out.push('\n');
    }
    out.push_str(INDENT);
    out.push('}');
    out
}

/// A route's list entry, `tracks = [` to `]`, indented for a route in a layout block.
pub fn list_text(list: RouteList, records: &[&str]) -> String {
    let (entry, item) = (INDENT.repeat(2), INDENT.repeat(3));
    let mut out = format!("{entry}{} = [\n", list.key());
    for r in records {
        out.push_str(&item);
        out.push_str(r);
        out.push_str(",\n");
    }
    out.push_str(&entry);
    out.push(']');
    out
}

/// `board` with its items renumbered in print order, derived data (pour fills) dropped and
/// rule source positions cleared: the board its printed text reads back as.
pub fn canonical(board: &Board) -> Board {
    let mut b = board.clone();
    let mut next = 1u64;
    let mut renumber = |id: &mut ItemId| {
        *id = ItemId(next);
        next += 1;
    };
    macro_rules! renumber_map {
        ($field:ident) => {{
            let items = std::mem::take(&mut b.$field);
            b.$field = items
                .into_values()
                .map(|mut item| {
                    renumber(&mut item.id);
                    (item.id, item)
                })
                .collect();
        }};
    }
    renumber_map!(footprints);
    renumber_map!(fiducials);
    // Tracks and vias print route by route.
    let mut tracks = std::mem::take(&mut b.tracks);
    let mut vias = std::mem::take(&mut b.vias);
    for route in routes(board) {
        for id in route.tracks {
            let mut t = tracks.remove(&id).expect("a routed track");
            renumber(&mut t.id);
            b.tracks.insert(t.id, t);
        }
        for id in route.vias {
            let mut v = vias.remove(&id).expect("a routed via");
            renumber(&mut v.id);
            b.vias.insert(v.id, v);
        }
    }
    renumber_map!(zones);
    renumber_map!(keepouts);
    renumber_map!(texts);
    renumber_map!(graphics);
    renumber_map!(dimensions);
    b.next_id = next;
    for z in b.zones.values_mut() {
        z.fill.clear();
    }
    for r in &mut b.rules {
        r.source = SourceKey::default();
        r.order = SourceOrder::default();
    }
    for c in b.net_class_rules.values_mut() {
        c.source = SourceKey::default();
        c.order = SourceOrder::default();
    }
    b
}

/// Whether two boards are the same model: equal once both are [`canonical`].
pub fn same_board(a: &Board, b: &Board) -> bool {
    canonical(a) == canonical(b)
}
