//! Reading a `.circuit.layout` document into a board: the layout block, stack-up, rules,
//! footprints, copper, zones and the other board items, with their source sites.

use super::super::layout::{read_sync_section, SyncSection};
use super::*;
use crate::geom::mm;
use crate::geom::poly::Polygon;
use crate::library::Package;
use runmat_language::ast::{self, Expr, Headed, Item, Statement};
use runmat_language::document::UseItem;
use runmat_language::{parse_source, Dialect};
use runmat_rules::{SourceKey, SourceOrder};
use runmat_types::Span;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/* ------------------------------------------------------------------------------------------------
 * Reading
 * --------------------------------------------------------------------------------------------- */

pub(super) struct Reader<'a> {
    pub(super) path: &'a str,
    /// The text the statements' value spans index (a window's wrapper when re-reading one).
    pub(super) source: &'a str,
    pub(super) out: ParsedBoard,
    pub(super) sites: Sites,
    pub(super) ids: ReadIds,
}

/// The ids a read gives its items. A track, via, pour, keepout, text, graphic or dimension
/// writes its id (`id = 12`), so it keeps it through edits, deletes, undo and reopening. A whole
/// read numbers the items that write none (footprints, fiducials, hand-written copper) after
/// it, in source order, with the lowest ids no item writes.
#[derive(Default)]
pub(super) struct ReadIds {
    written: BTreeSet<ItemId>,
    numbered: BTreeSet<ItemId>,
    /// A whole read: unwritten items hold placeholders from [`PLACEHOLDER`] up until
    /// [`Reader::number_items`].
    whole: bool,
    placeholders: u64,
    /// In a window: numbered items that gave their id up to a later item that writes it.
    pub(super) moved: BTreeMap<ItemId, ItemId>,
}

/// The first placeholder id; written ids stay below it.
const PLACEHOLDER: u64 = 1 << 62;

impl ReadIds {
    pub(super) fn whole() -> ReadIds {
        ReadIds {
            whole: true,
            ..ReadIds::default()
        }
    }
}

/// The id an item's record writes, `id = 12`: a whole number from 1.
pub(super) fn written_id(v: Option<&Val>) -> Option<Read<ItemId>> {
    let V::Rec(entries) = &v?.v else {
        return None;
    };
    let (_, val) = entries.iter().find(|(k, _)| k == "id")?;
    Some(
        whole(val)
            .ok()
            .and_then(|n| u64::try_from(n).ok())
            .filter(|n| *n > 0 && *n < PLACEHOLDER)
            .map(ItemId)
            .ok_or_else(|| {
                diagnostic(
                    "circuit.value.invalid",
                    val.span,
                    "an item's id is a whole number from 1 to 2^62 − 1",
                )
            }),
    )
}

/// A statement's head: its word, name and value.
pub(super) struct Head {
    pub(super) word: String,
    pub(super) name: Option<(String, Span)>,
    pub(super) type_text: Option<String>,
    pub(super) value: Option<Val>,
    pub(super) span: Span,
}

pub(super) fn head(statement: &Statement) -> Read<Option<Head>> {
    let span = statement.span();
    let value = |e: Option<Expr>| e.as_ref().map(val).transpose();
    Ok(Some(match statement {
        Statement::Value(v) => Head {
            word: v.keyword(),
            name: v.name().map(|n| (n.text(), n.span())),
            type_text: v.type_text(),
            value: value(v.value())?,
            span,
        },
        Statement::Assignment(a) => {
            let target = a.target();
            if target.len() != 1 {
                return Err(diagnostic(
                    "circuit.board.invalid",
                    a.target_span(),
                    "expected a statement word such as `outline` or `track`",
                ));
            }
            Head {
                word: target[0].clone(),
                name: None,
                type_text: None,
                value: value(a.value())?,
                span,
            }
        }
        Statement::Command(c) => {
            // `net GND` / `net "+3V3"`: a name and nothing else.
            let name = match c.argument() {
                None => None,
                Some(Expr::Reference(r)) => Some((r.segments().join("."), r.span())),
                Some(Expr::String(s)) => Some((s.value(), s.span())),
                Some(other) => {
                    return Err(diagnostic(
                        "circuit.board.invalid",
                        other.span(),
                        format!("expected `{} <name> = <value>`", c.word()),
                    ))
                }
            };
            Head {
                word: c.word(),
                name,
                type_text: None,
                value: None,
                span,
            }
        }
        _ => return Ok(None),
    }))
}

pub(super) fn unquote_type(t: &str) -> String {
    match t.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        Some(inner) => inner.replace("\\\"", "\"").replace("\\\\", "\\"),
        None => t.to_owned(),
    }
}

pub(super) fn need_value(h: &Head) -> Read<&Val> {
    h.value.as_ref().ok_or_else(|| {
        diagnostic(
            "circuit.board.invalid",
            h.span,
            format!("`{}` needs `= <value>`", h.word),
        )
    })
}

pub(super) fn need_name(h: &Head) -> Read<String> {
    h.name.as_ref().map(|(n, _)| n.clone()).ok_or_else(|| {
        diagnostic(
            "circuit.board.invalid",
            h.span,
            format!("`{}` needs a name", h.word),
        )
    })
}

pub(super) fn polygon(f: &mut Fields) -> Read<Polygon> {
    let outer = ring(f.need(words::OUTLINE)?)?;
    let holes = f.or("holes", Vec::new(), rings)?;
    Ok(Polygon { outer, holes })
}

/// Parses a `.circuit.layout` source.
pub fn parse_board(path: &str, source: &str) -> ParsedBoard {
    let (mut out, board) = read_board(path, source);
    if out.diagnostics.is_empty() {
        out.board = board;
    }
    out
}

/// The box a layout's outline spans and its stackup's thickness, read even when the layout has
/// errors elsewhere (a package it doesn't define, say), so an assembly can still place the
/// board's box. `None` without a `layout` declaration or an outline.
pub fn board_extent(path: &str, source: &str) -> Option<(crate::geom::Rect, crate::geom::Coord)> {
    let board = read_board(path, source).1?;
    if board.outline.outer.is_empty() {
        return None;
    }
    Some((board.outline.bbox(), board.stackup.thickness()))
}

/// The parse and the board as read, whatever the diagnostics.
fn read_board(path: &str, source: &str) -> (ParsedBoard, Option<Board>) {
    let syntax = parse_source(Dialect::CircuitLayout, source);
    let mut reader = Reader {
        path,
        source,
        out: ParsedBoard {
            board: None,
            name: None,
            uses: Vec::new(),
            circuit: None,
            statements: Vec::new(),
            routes: Vec::new(),
            spans: BTreeMap::new(),
            sites: BTreeMap::new(),
            block: None,
            diagnostics: syntax.diagnostics.clone(),
            packages: HashMap::new(),
        },
        sites: Sites::default(),
        ids: ReadIds::whole(),
    };
    let mut board = None;
    for item in syntax.file().items() {
        match item {
            Item::Use(u) => reader.out.diagnostics.push(use_refused(&u)),
            Item::Import(i) => match import_uses(&i) {
                Ok(items) => reader.out.uses.extend(items),
                Err(e) => reader.out.diagnostics.push(e),
            },
            Item::Declaration(d) if d.keyword() == words::LAYOUT => {
                if board.is_some() {
                    reader.out.diagnostics.push(diagnostic(
                        "circuit.declaration.duplicate",
                        d.keyword_span(),
                        "a file holds one `layout`",
                    ));
                    continue;
                }
                let mut b = reader.layout(&d);
                reader.number_items(&mut b);
                board = Some(b);
            }
            Item::Declaration(_) | Item::Error(_) => {}
        }
    }
    if board.is_none() {
        reader.out.diagnostics.push(diagnostic(
            "circuit.board.invalid",
            Span::default(),
            "expected a `layout <name> { … }` declaration",
        ));
    }
    let mut out = reader.out;
    for d in &mut out.diagnostics {
        d.span = trim_span(source, d.span);
    }
    (out, board)
}

/// A layout's import of its circuit `name`, declared by the `.circuit` file `circuit_file`
/// beside the layout (`stem.circuit` or a path): `import { io } from "./io.circuit"`.
pub fn circuit_import(circuit_file: &str, name: &str) -> UseItem {
    let file = circuit_file.rsplit('/').next().unwrap_or(circuit_file);
    UseItem {
        symbol: Some((String::new(), name.to_owned())),
        from: format!("./{file}"),
        alias: None,
        revision: None,
        span: Span::default(),
    }
}

/// The error for a `use` line, which 0.7.4 replaces with `import`: the import to write.
pub(crate) fn use_refused(u: &ast::UseDeclaration) -> FeaSyntaxDiagnostic {
    let from = match u.source() {
        Some(ast::UseSource::Path(path)) => Some(path),
        Some(ast::UseSource::Package(segments)) => Some(segments.join(".")),
        None => None,
    };
    let pin = u
        .pin()
        .map(|r| format!(" @ {}", runmat_language::json::quote(&r)))
        .unwrap_or_default();
    let import = match (u.symbol(), from) {
        (Some((_, name)), from) => {
            let name = name.text();
            let spec = match u.alias() {
                Some(alias) => format!("{name} as {}", alias.text()),
                None => name.clone(),
            };
            let from = from.unwrap_or_else(|| format!("./{name}.circuit"));
            format!(
                "import {{ {spec} }} from {}{pin}",
                runmat_language::json::quote(&from)
            )
        }
        (None, Some(from)) if from.to_ascii_lowercase().ends_with(".circuit") => format!(
            "import {{ <entries> }} from {}{pin}",
            runmat_language::json::quote(&from)
        ),
        (None, Some(from)) => format!(
            "import * as {} from {}{pin}",
            u.alias().map(|a| a.text()).unwrap_or_else(|| "lib".into()),
            runmat_language::json::quote(&from)
        ),
        (None, None) => "import { <name> } from \"<path>\"".into(),
    };
    diagnostic(
        "circuit.board.invalid",
        u.span(),
        format!("`use` is replaced by `import` since 0.7.3: write `{import}`"),
    )
}

/// The names an `import` line gives a circuit or a layout. A name keeps the kind it is declared
/// with: the item's kind is empty until the file is read (`crate::runtime::modules`).
pub(crate) fn import_uses(import: &ast::Import) -> Read<Vec<UseItem>> {
    if !import.is_list_form() || import.is_export() {
        return Err(diagnostic("circuit.board.invalid", 
            import.span(),
            "expected `import { <name> } from \"<path>\"` or `import * as <name> from \"<folder>\"`",
        ));
    }
    let items = runmat_language::document::import_items(import);
    if items.is_empty() {
        return Err(diagnostic(
            "circuit.board.invalid",
            import.span(),
            "expected `import { <name> } from \"<path>\"`",
        ));
    }
    Ok(items
        .into_iter()
        .map(|mut item| {
            if let Some((kind, _)) = item.symbol.as_mut() {
                kind.clear();
            }
            item
        })
        .collect())
}

impl Reader<'_> {
    pub(super) fn note<T>(&mut self, r: Read<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                self.out.diagnostics.push(e);
                None
            }
        }
    }

    /// The id of the item `v` holds: the one it writes, else `reuse`, else the next free one.
    /// An id written twice is an error; an id an earlier unwritten item was numbered with goes
    /// to the item that writes it, and the earlier item takes the next free id.
    pub(super) fn item_id(
        &mut self,
        board: &mut Board,
        v: Option<&Val>,
        reuse: Option<ItemId>,
    ) -> ItemId {
        match written_id(v) {
            Some(Ok(id)) if !self.ids.written.contains(&id) => {
                if self.ids.numbered.remove(&id) {
                    let new = board.alloc();
                    if let Some(mut item) = super::reparse::take_item(board, id) {
                        item.set_id(new);
                        super::reparse::put_item(board, item);
                    }
                    if let Some(site) = self.out.sites.remove(&id) {
                        self.out.sites.insert(new, site);
                    }
                    if let Some(s) = self
                        .out
                        .statements
                        .iter_mut()
                        .rev()
                        .find(|s| s.item == Some(id))
                    {
                        s.item = Some(new);
                    }
                    self.ids.numbered.insert(new);
                    self.ids.moved.insert(id, new);
                }
                self.ids.written.insert(id);
                board.next_id = board.next_id.max(id.0 + 1);
                id
            }
            written => {
                match written {
                    Some(Ok(id)) => self.out.diagnostics.push(diagnostic(
                        "circuit.board.invalid",
                        v.map_or(Span::default(), |v| v.span),
                        format!(
                            "id {} is written on another item; each board item has its own id",
                            id.0
                        ),
                    )),
                    Some(Err(d)) => self.out.diagnostics.push(d),
                    None => {}
                }
                let reused = reuse
                    .filter(|r| !self.ids.written.contains(r) && !self.ids.numbered.contains(r));
                let id = match reused {
                    Some(id) => id,
                    None if self.ids.whole => {
                        self.ids.placeholders += 1;
                        ItemId(PLACEHOLDER + self.ids.placeholders - 1)
                    }
                    None => board.alloc(),
                };
                self.ids.numbered.insert(id);
                id
            }
        }
    }

    /// Ends a whole read: each unwritten item takes the lowest id no item writes, in source
    /// order, and the board's next id follows every id.
    pub(super) fn number_items(&mut self, board: &mut Board) {
        let mut free = (1u64..)
            .map(ItemId)
            .filter(|id| !self.ids.written.contains(id));
        let mut to: HashMap<ItemId, ItemId> = HashMap::new();
        for k in 0..self.ids.placeholders {
            let from = ItemId(PLACEHOLDER + k);
            let id = free.next().expect("ids below the placeholders");
            if let Some(mut item) = super::reparse::take_item(board, from) {
                item.set_id(id);
                super::reparse::put_item(board, item);
            }
            to.insert(from, id);
        }
        if to.is_empty() {
            return;
        }
        let sites = std::mem::take(&mut self.out.sites);
        self.out.sites = sites
            .into_iter()
            .map(|(id, site)| (to.get(&id).copied().unwrap_or(id), site))
            .collect();
        for s in &mut self.out.statements {
            if let Some(id) = s.item.as_mut() {
                if let Some(new) = to.get(id) {
                    *id = *new;
                }
            }
        }
        let last = to.values().map(|id| id.0).max().unwrap_or(0);
        board.next_id = board.next_id.max(last + 1);
        self.ids.placeholders = 0;
    }

    pub(super) fn record(&mut self, group: Group, site: String, span: Span, item: Option<ItemId>) {
        self.record_in(group, site, span, item, None);
    }

    fn record_in(
        &mut self,
        group: Group,
        site: String,
        span: Span,
        item: Option<ItemId>,
        route: Option<RouteKey>,
    ) {
        if let Some(id) = item {
            self.out.sites.insert(id, site.clone());
        }
        self.out.spans.insert(site.clone(), span);
        let written_id = item.is_some_and(|id| self.ids.written.contains(&id));
        self.out.statements.push(BoardStatement {
            group,
            site,
            span,
            item,
            route,
            written_id,
        });
    }

    /// `circuit = <name>`: the name must be one the file's imports give.
    fn circuit_field(&mut self, value: Option<Expr>, at: Span) {
        let name = match value {
            Some(Expr::Reference(r)) if r.segments().len() == 1 => r.segments().remove(0),
            Some(Expr::String(s)) => s.value(),
            _ => {
                self.out.diagnostics.push(diagnostic(
                    "circuit.board.invalid",
                    at,
                    "`circuit` names the imported circuit: `circuit = io`",
                ));
                return;
            }
        };
        if self.out.circuit.is_some() {
            self.out.diagnostics.push(diagnostic(
                "circuit.record.duplicate_field",
                at,
                "`circuit` is given twice",
            ));
            return;
        }
        let imported = self.out.uses.iter().any(|u| {
            u.alias
                .as_deref()
                .or(u.symbol.as_ref().map(|(_, n)| n.as_str()))
                == Some(name.as_str())
        });
        if !imported {
            self.out.diagnostics.push(diagnostic("circuit.board.invalid", 
                at,
                format!(
                    "`{name}` is not imported; import the circuit first: `import {{ {name} }} from \"./{name}.circuit\"`"
                ),
            ));
            return;
        }
        self.out.circuit = Some(name);
    }

    pub(super) fn layout(&mut self, d: &ast::Declaration) -> Board {
        let name = d.name().map(|n| n.text()).unwrap_or_default();
        let stem = Dialect::CircuitLayout.stem(self.path);
        if !self.path.is_empty() && name != stem {
            self.out.diagnostics.push(diagnostic(
                "circuit.declaration.name_mismatch",
                d.name().map_or(d.span(), |n| n.span()),
                format!("this layout is named `{name}`; its file is `{stem}`"),
            ));
        }
        self.out.name = Some(name.clone());
        let statements = match d.block() {
            Some(block) => {
                self.out.block = Some(block.span());
                block.statements()
            }
            None => Vec::new(),
        };
        // Pass 1: what the rest refers to — stackups, packages and nets.
        let mut stackups: Vec<Stackup> = Vec::new();
        let mut packages: HashMap<String, Package> = HashMap::new();
        let mut nets: Vec<BoardNet> = Vec::new();
        let mut net_ids: HashMap<String, NetId> = HashMap::new();
        for statement in &statements {
            match statement {
                Statement::Block(b) if b.keyword() == words::STACKUP => {
                    let name = b.name().map(|n| n.text()).unwrap_or_default();
                    let site = self.sites.named(words::STACKUP, &name);
                    self.record(Group::Stackup, site, statement.span(), None);
                    if let Some(s) = self.note(read_stackup(b, name)) {
                        if stackups.iter().any(|x| x.name == s.name) {
                            self.out.diagnostics.push(diagnostic(
                                "circuit.record.duplicate_field",
                                b.keyword_span(),
                                format!("stackup `{}` is given twice", s.name),
                            ));
                        }
                        stackups.push(s);
                    }
                }
                Statement::Value(v) if v.keyword() == words::PACKAGE => {
                    let key = v.name().map(|n| n.text()).unwrap_or_default();
                    let site = self.sites.named(words::PACKAGE, &key);
                    self.record(Group::Package, site, statement.span(), None);
                    if let Some(p) = self.note(read_package(&key, v.value(), statement.span())) {
                        if packages.insert(key.clone(), p).is_some() {
                            self.out.diagnostics.push(diagnostic(
                                "circuit.record.duplicate_field",
                                statement.span(),
                                format!("package `{key}` is given twice"),
                            ));
                        }
                    }
                }
                _ => {
                    let is_net = match statement {
                        Statement::Value(v) => v.keyword() == words::NET,
                        Statement::Command(c) => c.word() == words::NET,
                        _ => false,
                    };
                    if !is_net {
                        continue;
                    }
                    let Ok(Some(h)) = head(statement) else {
                        continue;
                    };
                    if h.word != words::NET {
                        continue;
                    }
                    let Some(name) = self.note(need_name(&h)) else {
                        continue;
                    };
                    let site = self.sites.named(words::NET, &name);
                    self.record(Group::Net, site, h.span, None);
                    if h.value.is_some() {
                        self.out.diagnostics.push(diagnostic(
                            "circuit.board.invalid",
                            h.span,
                            "a net is `net <name>` or `net <name> : <class>`",
                        ));
                    }
                    if net_ids.contains_key(&name) {
                        self.out.diagnostics.push(diagnostic(
                            "circuit.record.duplicate_field",
                            h.span,
                            format!("net `{name}` is given twice"),
                        ));
                        continue;
                    }
                    net_ids.insert(name.clone(), NetId(nets.len() as u32));
                    nets.push(BoardNet {
                        name,
                        class: h.type_text.as_deref().map(unquote_type),
                    });
                }
            }
        }
        self.out.packages = packages.clone();
        let mut stackups = stackups.into_iter();
        let main = stackups
            .next()
            .unwrap_or_else(|| Stackup::standard(2, mm(1.6), 1.0, 0.5));
        let mut board = Board::new(&name, Polygon::default(), main);
        board.stackups = stackups.map(|s| (s.name.clone(), s)).collect();
        board.nets = nets;
        let layers = Layers::of(&board.stackup);
        let ctx = Ctx {
            layers: &layers,
            nets: &net_ids,
            packages: &packages,
        };
        // Pass 2: everything else, in source order.
        let mut sync: Option<(SyncSection, Span)> = None;
        let mut routed: std::collections::HashSet<Option<String>> = Default::default();
        let mut outline_seen = false;
        let mut limits_seen = false;
        for statement in &statements {
            let at = statement.span();
            if let Statement::Block(b) = statement {
                match b.keyword().as_str() {
                    words::STACKUP => {}
                    words::SYNC => {
                        self.record(Group::Sync, "sync".into(), at, None);
                        if sync.is_some() {
                            self.out.diagnostics.push(diagnostic(
                                "circuit.board.invalid",
                                b.keyword_span(),
                                "a layout holds one `sync` section",
                            ));
                            continue;
                        }
                        if let Some(name) = b.name() {
                            self.out.diagnostics.push(diagnostic(
                                "circuit.board.invalid",
                                name.span(),
                                "the `sync` section takes no name",
                            ));
                        }
                        let inner = b.block().map(|b| b.statements()).unwrap_or_default();
                        let (section, errors) = read_sync_section(&inner, at);
                        self.out.diagnostics.extend(errors);
                        if let Some(section) = section {
                            sync = Some((section, at));
                        }
                    }
                    other => self.out.diagnostics.push(diagnostic(
                        "circuit.board.invalid",
                        b.keyword_span(),
                        format!("`{other} {{ … }}` is not a layout section"),
                    )),
                }
                continue;
            }
            // Packages were read in pass 1; their drawings aren't plain values.
            if matches!(statement, Statement::Value(v) if v.keyword() == words::PACKAGE) {
                continue;
            }
            if let Statement::Assignment(a) = statement {
                if a.target() == [words::CIRCUIT] {
                    self.circuit_field(a.value(), at);
                    continue;
                }
            }
            let h = match head(statement) {
                Ok(Some(h)) => h,
                Ok(None) => {
                    self.out.diagnostics.push(diagnostic(
                        "circuit.board.invalid",
                        at,
                        "expected a board statement such as `footprint`, `route` or `pour`",
                    ));
                    continue;
                }
                Err(e) => {
                    self.out.diagnostics.push(e);
                    continue;
                }
            };
            match h.word.as_str() {
                words::NET => {}
                words::OUTLINE => {
                    self.record(Group::Outline, "outline".into(), at, None);
                    if outline_seen {
                        self.out.diagnostics.push(diagnostic(
                            "circuit.record.duplicate_field",
                            at,
                            "`outline` is given twice",
                        ));
                    }
                    outline_seen = true;
                    if let Some(r) = self.note(need_value(&h).and_then(ring)) {
                        board.outline.outer = r;
                    }
                }
                words::CUTOUT => {
                    let site = self.sites.indexed(words::CUTOUT);
                    self.record(Group::Outline, site, at, None);
                    if let Some(r) = self.note(need_value(&h).and_then(ring)) {
                        board.outline.holes.push(r);
                    }
                }
                words::FABRICATION => {
                    self.record(Group::Limits, words::FABRICATION.into(), at, None);
                    if let Some(s) = self.note(need_value(&h).and_then(read_fabrication)) {
                        board.fabrication = Some(s);
                    }
                }
                words::LIMITS => {
                    self.record(Group::Limits, "limits".into(), at, None);
                    if limits_seen {
                        self.out.diagnostics.push(diagnostic(
                            "circuit.record.duplicate_field",
                            at,
                            "`limits` is given twice",
                        ));
                    }
                    limits_seen = true;
                    if let Some(l) =
                        self.note(need_value(&h).and_then(|v| read_limits(v, self.path)))
                    {
                        board.limits = l;
                    }
                }
                words::REGION => {
                    let r = need_name(&h).and_then(|name| {
                        let mut f = Fields::of(need_value(&h)?, "region")?;
                        let stackup = text(f.need(words::STACKUP)?)?;
                        let outline = polygon(&mut f)?;
                        f.finish()?;
                        Ok(StackRegion {
                            name,
                            outline,
                            stackup,
                        })
                    });
                    let site = self
                        .sites
                        .named(words::REGION, &h.name.clone().unwrap_or_default().0);
                    self.record(Group::Region, site, at, None);
                    if let Some(r) = self.note(r) {
                        board.regions.push(r);
                    }
                }
                w if FLEX_WORDS.contains(&w) => {
                    let site = match (&h.name, w) {
                        (_, words::FOLDING | words::FLEX_LIMITS) => w.to_owned(),
                        (name, _) => self.sites.named(w, &name.clone().unwrap_or_default().0),
                    };
                    let twice = self.out.spans.contains_key(&site);
                    self.record(Group::Flex, site, at, None);
                    if twice {
                        self.out.diagnostics.push(diagnostic(
                            "circuit.record.duplicate_field",
                            at,
                            format!("`{w}` is given twice"),
                        ));
                    }
                    let r = read_flex(&mut board.flex, &h, self.path);
                    self.note(r);
                }
                words::NET_CLASS => {
                    let name = h.name.clone().unwrap_or_default().0;
                    let site = self.sites.named(words::NET_CLASS, &name);
                    self.record(Group::NetClass, site, at, None);
                    let r = need_name(&h).and_then(|_| {
                        let mut f = Fields::of(need_value(&h)?, "net class")?;
                        f.rest()
                            .into_iter()
                            .map(|(k, v)| Ok((k.to_owned(), rule_value(v)?)))
                            .collect::<Read<Vec<_>>>()
                    });
                    if let Some(decls) = self.note(r) {
                        let c = crate::layout::NetClassRules {
                            decls,
                            source: SourceKey::new(self.path, at.start as u32, at.end as u32),
                            order: SourceOrder {
                                file_rank: 0,
                                offset: at.start as u32,
                            },
                        };
                        if board.net_class_rules.insert(name.clone(), c).is_some() {
                            self.out.diagnostics.push(diagnostic(
                                "circuit.record.duplicate_field",
                                at,
                                format!("net class `{name}` is given twice"),
                            ));
                        }
                    }
                }
                words::RULE => {
                    let name = h.name.clone().unwrap_or_default().0;
                    let site = self.sites.named(words::RULE, &name);
                    self.record(Group::Rule, site, at, None);
                    let order = SourceOrder {
                        file_rank: 0,
                        offset: at.start as u32,
                    };
                    let key = SourceKey::new(self.path, at.start as u32, at.end as u32);
                    let r = need_name(&h)
                        .and_then(|id| read_rule(&id, need_value(&h)?))
                        .map(|r| r.at(key, order));
                    if let Some(r) = self.note(r) {
                        if board.rules.iter().any(|x| x.id == r.id) {
                            self.out.diagnostics.push(diagnostic(
                                "circuit.record.duplicate_field",
                                at,
                                format!("rule `{}` is given twice", r.id),
                            ));
                        }
                        board.rules.push(r);
                    }
                }
                words::ROOM => {
                    let name = h.name.clone().unwrap_or_default().0;
                    let site = self.sites.named(words::ROOM, &name);
                    self.record(Group::Room, site, at, None);
                    let r = need_name(&h).and_then(|name| {
                        let mut f = Fields::of(need_value(&h)?, "room")?;
                        let outline = polygon(&mut f)?;
                        let members = f.or("members", Vec::new(), texts)?;
                        f.finish()?;
                        Ok(Room {
                            name,
                            outline,
                            members,
                        })
                    });
                    if let Some(r) = self.note(r) {
                        board.rooms.push(r);
                    }
                }
                words::ROUTE => {
                    let net = h.name.as_ref().map(|(n, _)| n.clone());
                    if !routed.insert(net.clone()) {
                        self.out.diagnostics.push(diagnostic("circuit.board.invalid", 
                            at,
                            match &net {
                                Some(n) => format!(
                                    "net `{n}` has a route already; a net's tracks and vias go in its one route"
                                ),
                                None => "the copper with no net has a route already; it goes in one `route = { … }`".into(),
                            },
                        ));
                    }
                    self.read_route(&mut board, &ctx, &h, at, &|s| s, &[]);
                }
                words::TRACK | words::ARC | words::VIA => {
                    let net = h
                        .name
                        .as_ref()
                        .map(|(n, _)| format!(" {}", name_text(n)))
                        .unwrap_or_default();
                    let list = if h.word == words::VIA {
                        words::VIAS
                    } else {
                        words::TRACKS
                    };
                    self.out.diagnostics.push(diagnostic(
                        "circuit.board.invalid",
                        at,
                        format!(
                            "a `{}` statement is replaced by its net's route since 0.7.3: write \
                             `route{net} = {{ {list} = [{{ … }}] }}`, one route per net",
                            h.word
                        ),
                    ));
                }
                w if ITEM_WORDS.contains(&w) => {
                    self.read_item(&mut board, &ctx, &h, at, None);
                }
                other => self.out.diagnostics.push(diagnostic(
                    "circuit.board.invalid",
                    at,
                    format!(
                        "`{other}` does not start a board statement; expected stackup, region, \
                         bend, folding, fold_state, coverlay, stiffener, tape, flex_limits, \
                         outline, cutout, limits, net_class, rule, net, room, footprint, \
                         fiducial, route, pour, keepout, text, graphic, dimension, package or \
                         sync"
                    ),
                )),
            }
        }
        for (source, message) in crate::flex::names::rule_faults(&board) {
            let span = runmat_types::Span {
                start: source.start as usize,
                end: source.end as usize,
            };
            self.out
                .diagnostics
                .push(diagnostic("circuit.board.rules", span, message));
        }
        for (subject, message) in crate::flex::names::faults(&board) {
            let span = subject_site(&board, subject)
                .and_then(|site| self.out.spans.get(&site).copied())
                .unwrap_or(d.span());
            self.out
                .diagnostics
                .push(diagnostic("circuit.board.flex", span, message));
        }
        self.out.statements.sort_by_key(|s| s.span.start);
        self.out.routes.sort_by_key(|r| r.span.start);
        if let Some((section, at)) = sync {
            board.sync = section.sync;
            let by_ref: HashMap<&str, ItemId> = board
                .footprints
                .values()
                .map(|f| (f.reference.as_str(), f.id))
                .collect();
            let mut links = Vec::new();
            for (reference, path) in &section.links {
                match by_ref.get(reference.as_str()) {
                    Some(id) => links.push((*id, path.clone())),
                    None => self.out.diagnostics.push(diagnostic("circuit.board.invalid", 
                        at,
                        format!("the sync section links footprint `{reference}`, which the board does not have"),
                    )),
                }
            }
            for (id, path) in links {
                if let Some(f) = board.footprints.get_mut(&id) {
                    f.component = Some(path);
                }
            }
        }
        board
    }

    /// Reads one item statement (footprint, fiducial, copper, via, pour, keepout, text,
    /// graphic or dimension) into `board`, under `reuse` or a new id. The item's id, whether
    /// or not it read.
    pub(super) fn read_item(
        &mut self,
        board: &mut Board,
        ctx: &Ctx,
        h: &Head,
        at: Span,
        reuse: Option<ItemId>,
    ) -> Option<ItemId> {
        let layers = ctx.layers;
        match h.word.as_str() {
            words::FOOTPRINT => {
                let name = h.name.clone().unwrap_or_default().0;
                let site = self.sites.named(words::FOOTPRINT, &name);
                let id = self.item_id(board, None, reuse);
                self.record(Group::Footprint, site, at, Some(id));
                let r = need_name(h).and_then(|r| ctx.footprint(id, r, need_value(h)?));
                if let Some(f) = self.note(r) {
                    board.footprints.insert(id, f);
                }
                Some(id)
            }
            words::FIDUCIAL => {
                let name = h.name.clone().unwrap_or_default().0;
                let site = self.sites.named(words::FIDUCIAL, &name);
                let id = self.item_id(board, None, reuse);
                self.record(Group::Fiducial, site, at, Some(id));
                let r = need_name(h).and_then(|name| {
                    let mut f = Fields::of(need_value(h)?, "fiducial")?;
                    let fid = Fiducial {
                        id,
                        name,
                        at: point(f.need("at")?)?,
                        side: f.or("side", Side::Top, side_of)?,
                        diameter: len(f.need("diameter")?)?,
                        opening: len(f.need("opening")?)?,
                        locked: f.or("locked", false, boolean)?,
                    };
                    f.finish()?;
                    Ok(fid)
                });
                if let Some(f) = self.note(r) {
                    board.fiducials.insert(id, f);
                }
                Some(id)
            }
            words::POUR => {
                let site = self.sites.indexed(words::POUR);
                let id = self.item_id(board, h.value.as_ref(), reuse);
                self.record(Group::Pour, site, at, Some(id));
                let r = ctx.pour(id, h);
                if let Some(z) = self.note(r) {
                    board.zones.insert(id, z);
                }
                Some(id)
            }
            words::KEEPOUT => {
                let site = self.sites.indexed(words::KEEPOUT);
                let id = self.item_id(board, h.value.as_ref(), reuse);
                self.record(Group::Keepout, site, at, Some(id));
                let r = ctx.keepout(id, h);
                if let Some(k) = self.note(r) {
                    board.keepouts.insert(id, k);
                }
                Some(id)
            }
            words::TEXT => {
                let site = self.sites.indexed(words::TEXT);
                let id = self.item_id(board, h.value.as_ref(), reuse);
                self.record(Group::Text, site, at, Some(id));
                let r = need_name(h).and_then(|text| {
                    let mut f = Fields::of(need_value(h)?, "text")?;
                    f.get("id");
                    let t = BoardText {
                        id,
                        layer: layers.layer(f.need("layer")?)?,
                        at: point(f.need("at")?)?,
                        text,
                        size: len(f.need("size")?)?,
                        thickness: len(f.need("thickness")?)?,
                        angle: f.or("angle", 0.0, angle)?,
                        mirrored: f.or("mirrored", false, boolean)?,
                    };
                    f.finish()?;
                    Ok(t)
                });
                if let Some(t) = self.note(r) {
                    board.texts.insert(id, t);
                }
                Some(id)
            }
            words::GRAPHIC => {
                let site = self.sites.indexed(words::GRAPHIC);
                let id = self.item_id(board, h.value.as_ref(), reuse);
                self.record(Group::Graphic, site, at, Some(id));
                let r = need_name(h).and_then(|kind| {
                    let mut f = Fields::of(need_value(h)?, "graphic")?;
                    f.get("id");
                    let layer = layers.layer(f.need("layer")?)?;
                    let graphic = read_graphic(&kind, &mut f, h.span)?;
                    f.finish()?;
                    Ok(BoardGraphic { id, layer, graphic })
                });
                if let Some(g) = self.note(r) {
                    board.graphics.insert(id, g);
                }
                Some(id)
            }
            words::DIMENSION => {
                let site = self.sites.indexed(words::DIMENSION);
                let id = self.item_id(board, h.value.as_ref(), reuse);
                self.record(Group::Dimension, site, at, Some(id));
                let r = need_value(h).and_then(|v| {
                    let mut f = Fields::of(v, "dimension")?;
                    f.get("id");
                    let d = Dimension {
                        id,
                        layer: layers.layer(f.need("layer")?)?,
                        a: point(f.need("from")?)?,
                        b: point(f.need("to")?)?,
                        offset: f.or("offset", 0, len)?,
                        precision: f.or("precision", 2, |v| {
                            u8::try_from(whole(v)?).map_err(|_| {
                                diagnostic("circuit.board.invalid", v.span, "precision is 0 to 255")
                            })
                        })?,
                    };
                    f.finish()?;
                    Ok(d)
                });
                if let Some(d) = self.note(r) {
                    board.dimensions.insert(id, d);
                }
                Some(id)
            }
            _ => None,
        }
    }

    /// Reads `route <net> = { tracks = [ … ], vias = [ … ] }` into `board`: one item per
    /// track and via, in source order, under the ids `reuse` gives (by that order) or new
    /// ones. `to_file` moves a span of [`Reader::source`] into the file. The items' ids, or
    /// `None` when the route doesn't read.
    pub(super) fn read_route(
        &mut self,
        board: &mut Board,
        ctx: &Ctx,
        h: &Head,
        at: Span,
        to_file: &dyn Fn(Span) -> Span,
        reuse: &[Option<ItemId>],
    ) -> Option<Vec<ItemId>> {
        let net_name = h.name.as_ref().map(|(n, _)| n.clone());
        let site = match &net_name {
            Some(n) => self.sites.named(words::ROUTE, n),
            None => words::ROUTE.to_owned(),
        };
        self.out.spans.insert(site.clone(), at);
        let source = self.source;
        let read = (|| {
            let net = ctx.head_net(h)?;
            let value = need_value(h)?;
            let mut f = Fields::of(value, "route")?;
            let mut lists = Vec::new();
            for list in [RouteList::Tracks, RouteList::Vias] {
                if let Some(v) = f.get(list.key()) {
                    let V::List(items) = &v.v else {
                        return Err(diagnostic(
                            "circuit.board.invalid",
                            v.span,
                            format!(
                                "a route's `{}` are a list of records `[{{ … }}, …]`",
                                list.key()
                            ),
                        ));
                    };
                    lists.push((list, v, items));
                }
            }
            f.finish()?;
            if lists.is_empty() {
                return Err(diagnostic(
                    "circuit.board.invalid",
                    value.span,
                    "a route holds `tracks = [ … ]`, `vias = [ … ]` or both",
                ));
            }
            lists.sort_by_key(|(_, v, _)| v.span.start);
            Ok((net, lists))
        })();
        let (net, lists) = self.note(read)?;
        let mut spans = Vec::with_capacity(lists.len());
        let mut elements: Vec<(RouteList, &Val)> = Vec::new();
        for (list, v, items) in &lists {
            let items_span = trim_span(source, v.span);
            spans.push(RouteListSpan {
                list: *list,
                entry: to_file(Span {
                    start: entry_start(source, items_span.start, list.key()),
                    end: items_span.end,
                }),
                items: to_file(items_span),
            });
            elements.extend(items.iter().map(|e| (*list, e)));
        }
        self.out.routes.push(RouteStatement {
            net: net_name.clone(),
            site,
            span: at,
            lists: spans,
        });
        let copper = board.copper_count();
        let mut ids = Vec::with_capacity(elements.len());
        for (k, (list, e)) in elements.into_iter().enumerate() {
            let id = self.item_id(board, Some(e), reuse.get(k).copied().flatten());
            let span = to_file(trim_span(source, e.span));
            let key = Some(RouteKey {
                net: net_name.clone(),
                list,
            });
            match list {
                RouteList::Tracks => {
                    let arc =
                        matches!(&e.v, V::Rec(entries) if entries.iter().any(|(k, _)| k == "mid"));
                    let word = if arc { words::ARC } else { words::TRACK };
                    let site = self.sites.indexed(word);
                    self.record_in(Group::Copper, site, span, Some(id), key);
                    if let Some(t) = self.note(ctx.track(id, net, e)) {
                        board.tracks.insert(id, t);
                    }
                }
                RouteList::Vias => {
                    let site = self.sites.indexed(words::VIA);
                    self.record_in(Group::Via, site, span, Some(id), key);
                    if let Some(v) = self.note(ctx.via(id, net, e, copper)) {
                        board.vias.insert(id, v);
                    }
                }
            }
            ids.push(id);
        }
        for id in &mut ids {
            if let Some(new) = self.ids.moved.get(id) {
                *id = *new;
            }
        }
        Some(ids)
    }
}

/// A route value's tracks and vias in source order, each with its list; what doesn't read as
/// a list is left out (the reader reports it).
pub(super) fn route_values(value: &Val) -> Vec<(RouteList, &Val)> {
    let V::Rec(entries) = &value.v else {
        return Vec::new();
    };
    let mut lists: Vec<(RouteList, &Val)> = entries
        .iter()
        .filter_map(|(k, v)| {
            let list = [RouteList::Tracks, RouteList::Vias]
                .into_iter()
                .find(|l| l.key() == k)?;
            Some((list, v))
        })
        .collect();
    lists.sort_by_key(|(_, v)| v.span.start);
    let mut out = Vec::new();
    for (list, v) in lists {
        if let V::List(items) = &v.v {
            out.extend(items.iter().map(|e| (list, e)));
        }
    }
    out
}

/// Where the entry `key = <value>` starts, its value starting at `value_start` of `source`.
pub(super) fn entry_start(source: &str, value_start: usize, key: &str) -> usize {
    let before = source[..value_start].trim_end();
    let Some(before) = before.strip_suffix('=') else {
        return value_start;
    };
    let before = before.trim_end();
    match before.strip_suffix(key) {
        Some(rest) => rest.len(),
        None => value_start,
    }
}
