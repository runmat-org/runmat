//! Board commands drawn in the board view: route, via, pour, fill, keepout, room, outline and
//! dimension take their points from canvas picks.
//!
//! The board canvas picks a point as `point:x,y` (board millimetres). A command reads its
//! points from its `points` field, in pick order, or from the selection's point picks when
//! the field is empty. Nets come from the `net` field or from a picked pad, track or via.

use crate::geom::poly::{area2, Polygon};
use crate::geom::{mm, Coord, Point};
use crate::item_ref::ItemRef;
use crate::layer_set::CopperIndex;
use crate::layout::{copper_name, Board, KeepoutRules, Layer, PadConnect};
use crate::syntax::board_edit::BoardEdit;
use serde_json::{Map, Value};

/// `point:12.5,-3` → the point in board nanometres.
pub fn parse_point(id: &str) -> Option<Point> {
    let (x, y) = ItemRef::parse(id)?.xy_mm()?;
    Some(Point::mm(x, y))
}

/// The id a canvas pick of `p` (mm) carries.
pub fn point_id(x_mm: f64, y_mm: f64) -> String {
    ItemRef::point(x_mm, y_mm).to_string()
}

fn ids(values: &Map<String, Value>, field: &str) -> Vec<String> {
    match values.get(field) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| match v {
                Value::String(s) => Some(s.clone()),
                // `[x, y]` in millimetres.
                Value::Array(xy) if xy.len() == 2 => {
                    let (x, y) = (xy[0].as_f64()?, xy[1].as_f64()?);
                    Some(point_id(x, y))
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// The command's points: its `points` field, else the selection's point picks.
pub fn points(values: &Map<String, Value>, selection: &[String]) -> Vec<Point> {
    let field: Vec<Point> = ids(values, "points")
        .iter()
        .filter_map(|s| parse_point(s))
        .collect();
    if !field.is_empty() {
        return field;
    }
    selection.iter().filter_map(|s| parse_point(s)).collect()
}

fn text<'a>(values: &'a Map<String, Value>, id: &str) -> Option<&'a str> {
    values
        .get(id)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
}

fn number(values: &Map<String, Value>, id: &str) -> Option<f64> {
    values.get(id).and_then(Value::as_f64)
}

fn length(values: &Map<String, Value>, id: &str) -> Option<Coord> {
    number(values, id).map(mm)
}

/// A copper layer as the layer field writes it: `Top`, `Bottom`, `Inner 2`, or a stack-up name.
pub fn copper_layer(board: &Board, name: &str) -> Result<String, String> {
    let n = board.copper_count();
    let lower = name.trim().to_ascii_lowercase();
    let index = match lower.as_str() {
        "top" | "front" => Some(0),
        "bottom" | "back" => Some(n.saturating_sub(1)),
        _ => lower
            .strip_prefix("inner")
            .and_then(|k| k.trim().parse::<CopperIndex>().ok())
            .filter(|k| *k >= 1 && *k + 1 < n),
    };
    if let Some(i) = index {
        return Ok(copper_name(i, n));
    }
    let names = board.stackup.copper_names();
    if names.iter().any(|x| x == name) || (0..n).any(|i| copper_name(i, n) == name) {
        return Ok(name.to_owned());
    }
    Err(format!("`{name}` is not a copper layer of this board"))
}

fn layer_value(board: &Board, values: &Map<String, Value>) -> Result<String, String> {
    copper_layer(board, text(values, "layer").unwrap_or("Top"))
}

/// The net: the `net` field (a net or a pad, track or via pick). A request without the field
/// (an agent's, a script's) takes the first selected item's net; a form sends the field, and a
/// field the user left empty is no net, never the selection's.
fn net(board: &Board, values: &Map<String, Value>, selection: &[String]) -> Option<String> {
    let from: &[String] = if values.contains_key("net") {
        &[]
    } else {
        selection
    };
    ids(values, "net")
        .iter()
        .chain(from.iter())
        .find_map(|id| net_of_pick(board, id))
}

fn net_of_pick(board: &Board, id: &str) -> Option<String> {
    let r = ItemRef::read(id, ItemRef::Net)?;
    if matches!(r, ItemRef::Zone(_)) {
        return None;
    }
    r.net_on(board).map(|n| board.net_name(n).to_owned())
}

/// The net of the copper at `at` on any layer: a pad, a track, a via, else a pour's outline.
pub fn copper_net_at(board: &Board, at: Point) -> Option<String> {
    let name = |n: crate::layout::NetId| board.net_name(n).to_owned();
    let dot = crate::geom::shape::Prim::circle(at, 0);
    if let Some(n) = board
        .all_pads()
        .into_iter()
        .find(|p| p.net.is_some() && p.prim.gap(&dot) <= 0.0)
        .and_then(|p| p.net)
    {
        return Some(name(n));
    }
    if let Some(n) = board
        .vias
        .values()
        .find(|v| v.net.is_some() && v.at.dist(at) <= v.diameter as f64 / 2.0)
        .and_then(|v| v.net)
    {
        return Some(name(n));
    }
    if let Some(n) = board
        .tracks
        .values()
        .find(|t| t.net.is_some() && t.prims().iter().any(|p| p.gap(&dot) <= 0.0))
        .and_then(|t| t.net)
    {
        return Some(name(n));
    }
    board
        .zones
        .values()
        .find(|z| z.net.is_some() && z.outline.contains(at) == Some(true))
        .and_then(|z| z.net)
        .map(name)
}

/// `0.3/0.6` → (drill, diameter).
fn via_size(s: &str) -> Result<(Coord, Coord), String> {
    let (d, od) = s
        .split_once('/')
        .ok_or_else(|| format!("via size `{s}` is drill/diameter in mm, like 0.3/0.6"))?;
    let parse = |v: &str| {
        v.trim()
            .trim_end_matches("mm")
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("via size `{s}` is drill/diameter in mm, like 0.3/0.6"))
    };
    let (drill, diameter) = (parse(d)?, parse(od)?);
    if drill <= 0.0 || diameter <= drill {
        return Err(format!(
            "via size `{s}`: the diameter must exceed the drill"
        ));
    }
    Ok((mm(drill), mm(diameter)))
}

/// A closed outline from three or more points, counter-clockwise.
pub(crate) fn polygon(points: &[Point], what: &str) -> Result<Polygon, String> {
    let mut ring: Vec<Point> = points.to_vec();
    if ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
    ring.dedup();
    if ring.len() < 3 {
        return Err(format!("click at least three points for the {what}"));
    }
    let a = area2(&ring);
    if a == 0 {
        return Err(format!("the {what}'s points are in a line"));
    }
    if a < 0 {
        ring.reverse();
    }
    Ok(Polygon {
        outer: ring,
        holes: Vec::new(),
    })
}

/// A user layer by name (`Mech1` → User 1, `Dwgs.User` → User 0).
fn drawing_layer(name: &str) -> Layer {
    let lower = name.to_ascii_lowercase();
    if lower == "dwgs.user" || lower == "drawing" {
        return Layer::User(0);
    }
    let digits: String = lower.chars().filter(char::is_ascii_digit).collect();
    Layer::User(digits.parse().unwrap_or(1))
}

/// The model edit of a board command drawn in the board view.
pub fn drawn_edit(
    board: &Board,
    command: &str,
    values: &Map<String, Value>,
    selection: &[String],
) -> Result<BoardEdit, String> {
    let pts = points(values, selection);
    match command {
        "board.route" => {
            if pts.len() < 2 {
                return Err(
                    "click the route's start and at least one more point in the board view".into(),
                );
            }
            let net = Some(
                net(board, values, selection)
                    .ok_or("pick the route's net: a net, or a pad, track or via on it")?,
            );
            let layer = layer_value(board, values)?;
            // No width written: the net's width on this layer from its rules (an impedance
            // class's solved width, else its class or board width).
            let width = match length(values, "width") {
                Some(w) => w,
                None => {
                    let n = board.copper_count();
                    let names = board.stackup.copper_names();
                    let index = (0..n).find(|i| {
                        copper_name(*i, n) == layer || names.get(*i as usize) == Some(&layer)
                    });
                    let (rules, _) = crate::board_rules::BoardRules::for_board(board);
                    match index {
                        Some(l) => rules.width_on(
                            board,
                            net.as_deref().and_then(|x| board.net(x)),
                            l,
                            mm(0.15),
                        ),
                        None => mm(0.15),
                    }
                }
            };
            Ok(BoardEdit::Route {
                net,
                layer,
                width,
                points: pts,
            })
        }
        "board.place-via" => {
            let at = *pts.first().ok_or("click where the via goes")?;
            let n = board.copper_count();
            // No net picked: the net of the copper the via lands on (a pad, track, via or pour).
            let net = net(board, values, selection).or_else(|| copper_net_at(board, at));
            // No size typed: the via its net's class sets, else 0.3/0.6.
            let (drill, diameter) = match text(values, "size") {
                Some(size) => via_size(size)?,
                None => {
                    let (rules, _) = crate::board_rules::BoardRules::for_board(board);
                    rules
                        .via_for(board, net.as_deref().and_then(|x| board.net(x)))
                        .unwrap_or((mm(0.3), mm(0.6)))
                }
            };
            let span = match text(values, "span").unwrap_or("through") {
                "blind" => Some((copper_name(0, n), copper_name(1.min(n - 1), n))),
                "buried" if n > 3 => Some((copper_name(1, n), copper_name(n - 2, n))),
                "micro" => Some((copper_name(0, n), copper_name(1.min(n - 1), n))),
                _ => None,
            };
            Ok(BoardEdit::Via {
                net,
                at,
                diameter,
                drill,
                micro: text(values, "span") == Some("micro"),
                span,
            })
        }
        "board.pour" | "board.fill" => {
            let action = text(values, "action").unwrap_or("draw");
            let split = command == "board.pour" && action == "split_plane";
            if command == "board.pour" && action != "draw" && !split {
                return Err(format!("{action} isn't drawn in the board view"));
            }
            let fill = command == "board.fill";
            // A split plane is a pour on a plane layer (the first inner layer unless one is
            // given) above every pour already there, so its net takes its outline out of the plane.
            let layer = match text(values, "layer") {
                None if split && board.copper_count() > 2 => copper_name(1, board.copper_count()),
                _ => layer_value(board, values)?,
            };
            let priority = if split {
                let n = board.copper_count();
                board
                    .zones
                    .values()
                    .filter(|z| z.layers.iter().any(|&i| copper_name(i, n) == layer))
                    .map(|z| z.priority + 1)
                    .max()
                    .unwrap_or(0)
            } else {
                values
                    .get("priority")
                    .and_then(serde_json::Value::as_f64)
                    .map_or(0, |p| p as i32)
            };
            // A pour connects to its net; copper with no net is a fill.
            let outline = polygon(&pts, if fill { "fill" } else { "pour" })?;
            let net = net(board, values, selection);
            if !fill && net.is_none() {
                return Err("pick the pour's net (copper with no net is a fill)".into());
            }
            Ok(BoardEdit::Pour {
                net,
                layers: vec![layer],
                outline,
                clearance: if fill {
                    None
                } else {
                    length(values, "clearance")
                },
                connect: match text(values, "connect") {
                    _ if fill => PadConnect::Solid,
                    Some("solid") => PadConnect::Solid,
                    Some("relief-tht") => PadConnect::ThermalThtOnly,
                    Some("none") => PadConnect::None,
                    _ => PadConnect::Thermal,
                },
                priority,
            })
        }
        "board.keepout" => {
            // Each kind of item it keeps out, any combination; an unset box keeps it out.
            let keeps = |id: &str| values.get(id).and_then(Value::as_bool).unwrap_or(true);
            let rules = KeepoutRules {
                tracks: keeps("tracks"),
                vias: keeps("vias"),
                pads: keeps("pads"),
                pours: keeps("pours"),
                footprints: keeps("components"),
                max_height: None,
            };
            if !(rules.tracks || rules.vias || rules.pads || rules.pours || rules.footprints) {
                return Err("tick at least one kind of item for the keepout to keep out".into());
            }
            let name = text(values, "name")
                .map(str::to_owned)
                .unwrap_or_else(|| format!("keepout-{}", board.keepouts.len() + 1));
            Ok(BoardEdit::Keepout {
                name,
                outline: polygon(&pts, "keepout")?,
                layers: vec![layer_value(board, values)?],
                rules,
                replaces: None,
            })
        }
        "board.room" => {
            let name = text(values, "name").ok_or("name the room")?.to_owned();
            let members: Vec<String> = ids(values, "components")
                .into_iter()
                .chain(
                    selection
                        .iter()
                        .filter(|s| ItemRef::parse(s).is_some_and(|r| r.component().is_some()))
                        .cloned(),
                )
                .filter_map(|s| ItemRef::read(&s, ItemRef::Component))
                .filter_map(|r| r.component().map(str::to_owned))
                .fold(Vec::new(), |mut v, s| {
                    if !v.contains(&s) {
                        v.push(s);
                    }
                    v
                });
            // Redrawing an existing room with no components picked keeps its members.
            let members = if members.is_empty() {
                board
                    .rooms
                    .iter()
                    .find(|r| r.name == name)
                    .map(|r| r.members.clone())
                    .unwrap_or_default()
            } else {
                members
            };
            let outline = if pts.len() >= 3 {
                polygon(&pts, "room")?
            } else {
                // Around the members' bodies, with a 1 mm margin.
                let mut r = crate::geom::Rect::EMPTY;
                for m in &members {
                    if let Some(f) = board.footprint_by_ref(m) {
                        r = r.union(f.bbox());
                    }
                }
                if r.is_empty() {
                    return Err("click the room's corners, or pick its components".into());
                }
                let r = r.inflate(mm(1.0));
                polygon(
                    &[
                        r.min,
                        Point::new(r.max.x, r.min.y),
                        r.max,
                        Point::new(r.min.x, r.max.y),
                    ],
                    "room",
                )?
            };
            Ok(BoardEdit::Room {
                name,
                outline,
                members,
                replaces: None,
            })
        }
        "board.outline" if text(values, "source") == Some("enclosure") => {
            enclosure_outline(values, selection)
        }
        "board.outline" => Ok(BoardEdit::Outline {
            outline: polygon(&pts, "board outline")?,
        }),
        "board.dimension" => {
            // Two clicked points, or the centres of two picked items; a third point sets the offset.
            let mut ends: Vec<Point> = pts.iter().take(2).copied().collect();
            if ends.len() < 2 {
                for id in ids(values, "items").iter().chain(selection.iter()) {
                    if let Some(p) = centre(board, id) {
                        ends.push(p);
                    }
                    if ends.len() == 2 {
                        break;
                    }
                }
            }
            let [a, b] = ends[..] else {
                return Err("click the two points to dimension".into());
            };
            if a == b {
                return Err("the dimension's points coincide".into());
            }
            let offset = match pts.get(2) {
                Some(p) => {
                    let (dx, dy) = ((b.x - a.x) as f64, (b.y - a.y) as f64);
                    let len = dx.hypot(dy);
                    (((p.x - a.x) as f64 * -dy + (p.y - a.y) as f64 * dx) / len).round() as Coord
                }
                None => length(values, "offset").unwrap_or(mm(2.0)),
            };
            Ok(BoardEdit::Dimension {
                layer: drawing_layer(text(values, "layer").unwrap_or("Mech1")),
                a,
                b,
                offset,
                replaces: None,
            })
        }
        other => Err(format!("{other} isn't drawn in the board view")),
    }
}

/// The face a `face` field or the selection names (`face:<reference>`).
fn picked_face(values: &Map<String, Value>, selection: &[String]) -> Option<String> {
    ids(values, "face")
        .into_iter()
        .chain(selection.iter().cloned())
        .find(|id| id.starts_with("face:") && id.len() > "face:".len())
}

/// A ring of `[x, y]` millimetre pairs.
fn ring_mm(value: &Value) -> Vec<Point> {
    value
        .as_array()
        .map(|points| {
            points
                .iter()
                .filter_map(|xy| {
                    let xy = xy.as_array()?;
                    let (x, y) = (xy.first()?.as_f64()?, xy.get(1)?.as_f64()?);
                    (x.is_finite() && y.is_finite()).then(|| Point::mm(x, y))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// `board.outline` From = Enclosure part: the outline of a face of the enclosure part, flat and
/// parallel to the board. The host evaluates the part (the circuit compiler has no solid
/// kernel) and sends the face's boundary as `face_outline`: rings of `[x, y]` mm in board
/// axes, the outer boundary first and each hole after it. A hole becomes a board cutout.
fn enclosure_outline(
    values: &Map<String, Value>,
    selection: &[String],
) -> Result<BoardEdit, String> {
    let part = text(values, "part").unwrap_or(crate::commands::ENCLOSURE_PART);
    let face = picked_face(values, selection)
        .ok_or_else(|| format!("pick a face of {part} for the board outline"))?;
    let rings: Vec<Vec<Point>> = values
        .get("face_outline")
        .and_then(Value::as_array)
        .map(|rings| rings.iter().map(ring_mm).filter(|r| r.len() >= 3).collect())
        .unwrap_or_default();
    let Some((outer, holes)) = rings.split_first() else {
        return Err(format!(
            "{} of {part} isn't a flat face parallel to the board",
            &face["face:".len()..]
        ));
    };
    let mut outline = polygon(outer, "board outline")?;
    for hole in holes {
        let mut ring = polygon(hole, "cutout")?.outer;
        // Holes wind clockwise.
        ring.reverse();
        outline.holes.push(ring);
    }
    Ok(BoardEdit::Outline { outline })
}

/// Where a picked item sits, for dimensions between items.
fn centre(board: &Board, id: &str) -> Option<Point> {
    ItemRef::parse(id)?.centre_on(board)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_ids_round_trip() {
        assert_eq!(point_id(12.5, -3.0), "point:12.5,-3");
        assert_eq!(parse_point("point:12.5,-3"), Some(Point::mm(12.5, -3.0)));
        assert_eq!(parse_point("pad:R1.2"), None);
        assert_eq!(via_size("0.3/0.6"), Ok((mm(0.3), mm(0.6))));
        assert!(via_size("0.6/0.3").is_err());
    }

    #[test]
    fn outlines_wind_counter_clockwise() {
        let cw = [
            Point::mm(0.0, 0.0),
            Point::mm(0.0, 5.0),
            Point::mm(5.0, 5.0),
            Point::mm(5.0, 0.0),
        ];
        let p = polygon(&cw, "pour").unwrap();
        assert!(area2(&p.outer) > 0);
        assert!(polygon(&cw[..2], "pour").is_err());
    }

    fn values(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap()
    }

    #[test]
    fn an_enclosure_face_gives_the_outline_and_its_holes_cutouts() {
        let v = values(serde_json::json!({
            "source": "enclosure",
            "part": "enclosure.part",
            "face": "face:feature.floor.face.end",
            "face_outline": [
                [[0.0, 0.0], [0.0, 30.0], [40.0, 30.0], [40.0, 0.0]],
                [[10.0, 10.0], [14.0, 10.0], [14.0, 14.0], [10.0, 14.0]]
            ]
        }));
        let Ok(BoardEdit::Outline { outline }) = enclosure_outline(&v, &[]) else {
            panic!("an outline");
        };
        assert!(area2(&outline.outer) > 0, "outer counter-clockwise");
        assert_eq!(outline.holes.len(), 1);
        assert!(area2(&outline.holes[0]) < 0, "holes clockwise");
    }

    #[test]
    fn an_enclosure_outline_needs_a_flat_face() {
        // An empty Part is enclosure.part.
        let none = values(serde_json::json!({ "source": "enclosure" }));
        assert_eq!(
            enclosure_outline(&none, &[]).unwrap_err(),
            "pick a face of enclosure.part for the board outline"
        );
        let curved = values(serde_json::json!({
            "source": "enclosure", "part": "enclosure.part", "face": ["face:feature.boss.face.side"]
        }));
        assert_eq!(
            enclosure_outline(&curved, &[]).unwrap_err(),
            "feature.boss.face.side of enclosure.part isn't a flat face parallel to the board"
        );
        // The selection's face serves when the field is empty.
        let mut picked = curved.clone();
        picked.remove("face");
        picked.insert(
            "face_outline".into(),
            serde_json::json!([[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]]]),
        );
        assert!(enclosure_outline(&picked, &["face:feature.lid.face.end".into()]).is_ok());
    }
}
