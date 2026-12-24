//! What an IPC-2581 file adds for a board with regions or flex statements.

use super::{area_features, dielectric_function, esc, layer_names, n, polygon, write_layer, Dict};
use crate::fab::flex::{adhesive, area_name, bend_step, bend_strip, coverlay, LayerTable};
use crate::flex::FlexModel;
use crate::geom::poly::PolySet;
use crate::geom::{mm, to_mm, Coord};
use crate::layout::{copper_name, Board, Side};
use crate::stack::{StackKind, StackLayer, Stackup};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

type LayerRow = (String, &'static str, &'static str);

pub(super) struct Extra<'a> {
    board: &'a Board,
    flex: &'a FlexModel,
    table: LayerTable<'a>,
    /// The file's layer for each layer of the table.
    names: Vec<String>,
    /// Every layer but the drills: name, function and side.
    pub layers: Vec<LayerRow>,
    /// Artwork by layer name, coverlay, stiffeners and adhesives.
    art: Vec<(String, PolySet)>,
    /// Materials: the specification's name, what it is of and its thickness.
    materials: Vec<(String, String, Coord)>,
}

fn side_name(s: Side) -> &'static str {
    match s {
        Side::Top => "TOP",
        Side::Bottom => "BOTTOM",
    }
}

/// A name the schema takes, not used before.
fn unique(name: &str, used: &mut BTreeSet<String>) -> String {
    let word = name.replace(':', "_");
    let mut out = word.clone();
    let mut k = 2;
    while out.is_empty() || !used.insert(out.clone()) {
        out = format!("{word}_{k}");
        k += 1;
    }
    out
}

impl<'a> Extra<'a> {
    pub fn of(board: &'a Board, flex: &'a FlexModel) -> Extra<'a> {
        let c = board.copper_count();
        let table = LayerTable::of(board, flex);
        let base = layer_names(board);
        let mut used: BTreeSet<String> = base.iter().map(|l| l.0.clone()).collect();
        let split = |l: &&LayerRow| l.2 == "TOP" && l.1 != "SIGNAL";
        let mut layers: Vec<LayerRow> = base.iter().take_while(split).cloned().collect();
        let mut art = Vec::new();
        let mut materials = Vec::new();
        let mut plates = |side: Side, layers: &mut Vec<LayerRow>, used: &mut BTreeSet<String>| {
            for s in board.flex.stiffeners.iter().filter(|s| s.side == side) {
                let glue = unique(&format!("ADHESIVE_{}", s.name), used);
                let mut own = vec![(glue.clone(), "DIELADHV", side_name(side))];
                art.push((glue.clone(), adhesive(s)));
                materials.push((glue, s.attach.material.name.clone(), s.attach.thickness));
                if let Some(p) = &s.plate {
                    let plate = unique(&format!("STIFFENER_{}", s.name), used);
                    own.push((plate.clone(), "STIFFENER", side_name(side)));
                    art.push((plate.clone(), s.area()));
                    materials.push((plate, p.material.name.clone(), p.thickness));
                }
                if side == Side::Top {
                    own.reverse();
                }
                layers.extend(own);
            }
        };
        plates(Side::Top, &mut layers, &mut used);
        let mut names = Vec::new();
        let mut covered = Vec::new();
        let mut films = Vec::new();
        for t in &table.layers {
            let side = t.side.map_or("INTERNAL", side_name);
            let outer = |word: &str| format!("{word}_{side}");
            let name = match &t.layer.kind {
                StackKind::Copper { .. } => {
                    let name = copper_name(t.foil.unwrap_or(0), c);
                    layers.extend(base.iter().find(|l| l.0 == name).cloned());
                    name
                }
                // These are the base list's own rows.
                StackKind::SolderMask if t.side.is_some() => outer("MASK"),
                StackKind::Paste if t.side.is_some() => outer("PASTE"),
                StackKind::Silkscreen if t.side.is_some() => outer("SILK"),
                StackKind::Coverlay => {
                    let name = unique(&t.name, &mut used);
                    layers.push((name.clone(), "DIELCOVERLAY", side));
                    if let Some(s) = t.side.filter(|s| !covered.contains(s)) {
                        covered.push(s);
                        films.push((name.clone(), coverlay(flex, s)));
                    }
                    name
                }
                _ => {
                    let name = unique(&t.name, &mut used);
                    let function = t.layer.role().map_or("OTHER", dielectric_function);
                    layers.push((name.clone(), function, side));
                    name
                }
            };
            names.push(name);
        }
        plates(Side::Bottom, &mut layers, &mut used);
        layers.extend(
            base.into_iter()
                .filter(|l| l.2 == "BOTTOM" && l.1 != "SIGNAL"),
        );
        art.extend(films);
        let mut all = materials;
        for (t, name) in table.layers.iter().zip(&names) {
            all.push((
                name.clone(),
                t.layer.material.name.clone(),
                t.layer.thickness,
            ));
        }
        Extra {
            board,
            flex,
            table,
            names,
            layers,
            art,
            materials: all,
        }
    }

    /// One `Spec` per layer with a material: its name and finished thickness.
    pub fn specs(&self) -> String {
        let mut s = String::from("\n");
        for (name, material, thickness) in &self.materials {
            let _ = writeln!(
                s,
                "      <Spec name=\"{}\"><General type=\"MATERIAL\"><Property text=\"{}\"/><Property name=\"thickness\" value=\"{}\" unit=\"MM\" layerOrGroupRef=\"{}\"/></General></Spec>",
                spec(name),
                esc(material),
                n(*thickness),
                esc(name)
            );
        }
        s.push_str("    ");
        s
    }

    pub fn artwork(&self, ind: &str) -> String {
        let mut s = String::new();
        for (name, set) in &self.art {
            write_layer(
                &mut s,
                name,
                &BTreeMap::from([(None, area_features(set, ind))]),
                ind,
            );
        }
        s
    }

    fn stack_layers(&self, stack: &'a Stackup) -> Vec<(&str, &'a StackLayer)> {
        let area = self
            .flex
            .construction
            .areas
            .iter()
            .position(|a| a.stackup == *stack);
        let own = area.map(|k| self.table.areas[k].as_slice()).unwrap_or(&[]);
        own.iter()
            .map(|t| self.names[*t].as_str())
            .zip(&stack.layers)
            .collect()
    }

    fn stacks(&self) -> Vec<&'a Stackup> {
        let mut out: Vec<&Stackup> = Vec::new();
        for a in self.flex.construction.areas.iter().rev() {
            if !out.iter().any(|s| **s == a.stackup) {
                out.push(&a.stackup);
            }
        }
        out
    }

    /// One `Stackup` per construction in use, the board's own first.
    pub fn stackups(&self) -> String {
        let mut x = String::new();
        for s in self.stacks() {
            let total = s.thickness();
            let tolerance: Coord = s.layers.iter().map(|l| l.tolerance).sum();
            let (name, t, tol) = (stack_name(s), n(total), n(tolerance));
            let _ = writeln!(
                x,
                "      <Stackup name=\"{name}\" overallThickness=\"{t}\" tolPlus=\"{tol}\" tolMinus=\"{tol}\" whereMeasured=\"METAL\" stackupStatus=\"PROPOSED\" comment=\"{}\">\n        <StackupGroup name=\"GROUP_{name}\" thickness=\"{t}\" tolPlus=\"{tol}\" tolMinus=\"{tol}\">",
                if s.flexible { "flexible" } else { "rigid" }
            );
            for (k, (layer, l)) in self.stack_layers(s).into_iter().enumerate() {
                let tol = n(l.tolerance);
                let _ = writeln!(
                    x,
                    "          <StackupLayer layerOrGroupRef=\"{}\" thickness=\"{}\" tolPlus=\"{tol}\" tolMinus=\"{tol}\" sequence=\"{}\"><SpecRef id=\"{}\"/></StackupLayer>",
                    esc(layer),
                    n(l.thickness),
                    k + 1,
                    spec(layer)
                );
            }
            x.push_str("        </StackupGroup>\n      </Stackup>\n");
        }
        x
    }

    /// The bend areas, then the zones: the order a step lists them in.
    pub fn areas(&self, dict: &mut Dict, ind: &str) -> String {
        let mut s = String::new();
        let pen = dict.line(mm(0.05));
        let inner = format!("{ind}    ");
        for (k, b) in self.board.flex.bends.iter().enumerate() {
            let strip = bend_strip(self.flex, k);
            let Some(outline) = strip.polys.first() else {
                continue;
            };
            let step = bend_step(self.flex, k);
            let _ = writeln!(
                s,
                "{ind}<BendArea name=\"{}\"{} comment=\"{} deg, inside radius {} mm\">",
                esc(&b.name.replace(':', "_")),
                step.map(|k| format!(" sequenceNumber=\"{k}\""))
                    .unwrap_or_default(),
                b.angle,
                to_mm(b.radius)
            );
            let _ = writeln!(
                s,
                "{ind}  <CircularBend innerSide=\"{}\" innerRadius=\"{}\" innerAngle=\"{}\"><BendLine startX=\"{}\" startY=\"{}\" endX=\"{}\" endY=\"{}\"><LineDescRef id=\"{pen}\"/></BendLine></CircularBend>",
                if b.angle >= 0.0 { "TOP" } else { "BOTTOM" },
                n(b.radius),
                angle(b.angle.abs()),
                n(b.a.x),
                n(b.a.y),
                n(b.b.x),
                n(b.b.y)
            );
            let _ = writeln!(s, "{ind}  <Outline>");
            polygon(&mut s, "Polygon", &outline.outer, &inner);
            let _ = writeln!(
                s,
                "{ind}    <LineDescRef id=\"{pen}\"/>\n{ind}  </Outline>\n{ind}</BendArea>"
            );
        }
        for (k, a) in self.flex.construction.areas.iter().enumerate() {
            // A zone has one profile, so a construction in two pieces is two zones.
            for (i, p) in a.outline.polys.iter().enumerate() {
                let name = match a.outline.polys.len() {
                    1 => area_name(a).to_owned(),
                    _ => format!("{}_{}", area_name(a), i + 1),
                };
                let _ = writeln!(
                    s,
                    "{ind}<StackupZone name=\"{}\" stackupRef=\"{}\">\n{ind}  <Profile>",
                    esc(&name.replace(':', "_")),
                    stack_name(&a.stackup)
                );
                polygon(&mut s, "Polygon", &p.outer, &inner);
                for h in &p.holes {
                    let mut h = h.clone();
                    h.reverse();
                    polygon(&mut s, "Cutout", &h, &inner);
                }
                let _ = writeln!(s, "{ind}  </Profile>");
                for t in &self.table.areas[k] {
                    let name = esc(&self.names[*t]);
                    let _ = writeln!(s, "{ind}  <ZoneLayer layerOrGroupRef=\"{name}\"/>");
                }
                let _ = writeln!(s, "{ind}</StackupZone>");
            }
        }
        s
    }
}

fn spec(layer: &str) -> String {
    format!("MATERIAL {}", esc(layer))
}

fn stack_name(s: &Stackup) -> String {
    match s.name.as_str() {
        "" => "PRIMARY".into(),
        name => esc(&name.replace(':', "_")),
    }
}

/// An angle in the three significant digits and two decimals the schema allows. The exact
/// angle is in the bend's comment.
fn angle(a: f64) -> String {
    let decimals = if a >= 99.95 {
        0
    } else if a >= 9.995 {
        1
    } else {
        2
    };
    let s = format!("{a:.decimals$}");
    match s.contains('.') {
        true => s.trim_end_matches('0').trim_end_matches('.').to_owned(),
        false => s,
    }
}
