//! Incremental checks.

use super::*;

#[test]
fn an_edited_flex_board_checks_as_a_fresh_one() {
    let mut b = board(
        RIGID_FLEX_LAYOUT,
        &[("    net GND\n", "    rule t = { between = [\"track:in-region(link)\", \"copper\"], clearance = 0.2 mm }\n    net GND\n")],
    );
    let mut rules = rules_of(&b);
    let p = pairs(&b);
    let mut drc = Drc::run(&b, &rules, &p, &[]);
    let track = *b.tracks.keys().next().unwrap();
    let via = *b.vias.keys().next().unwrap();
    let part = b.footprint_by_ref("U1").unwrap().id;
    let seen = |d: &Drc| d.findings().len();
    let mut counts = vec![seen(&drc)];
    for step in 0..6 {
        let item = match step {
            0 => {
                b.tracks.get_mut(&track).unwrap().layer = 3;
                BItem::Track(track)
            }
            1 => {
                b.vias.get_mut(&via).unwrap().at = Point::mm(28.0, 8.2);
                BItem::Via(via)
            }
            2 => {
                b.footprints.get_mut(&part).unwrap().at = Point::mm(48.0, 10.0);
                BItem::Footprint(part)
            }
            3 => {
                b.tracks.get_mut(&track).unwrap().layer = 1;
                BItem::Track(track)
            }
            4 => {
                b.vias.get_mut(&via).unwrap().at = Point::mm(19.5, 8.2);
                BItem::Via(via)
            }
            _ => {
                b.footprints.get_mut(&part).unwrap().at = Point::mm(60.0, 10.0);
                BItem::Footprint(part)
            }
        };
        let mut items = vec![item];
        if let BItem::Footprint(f) = item {
            items.extend([BItem::Pad(f, 0), BItem::Pad(f, 1)]);
        }
        {
            let g = BoardGraph::new(&b, &p);
            rules.single.items_changed(&g, &items, &[]);
            rules.pair.items_changed(&g, &items, &[]);
        }
        drc.update(&b, &rules, &[item], &[], None);
        let fresh = Drc::run(&b, &rules_of(&b), &p, &[]);
        assert_eq!(drc.digest(), fresh.digest(), "step {step}");
        counts.push(seen(&drc));
    }
    assert!(counts.iter().any(|c| *c != counts[0]), "{counts:?}");
}
