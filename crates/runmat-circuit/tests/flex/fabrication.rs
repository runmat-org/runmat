//! The fabrication set of the two flex boards, read back by [`crate::readback`]: every format
//! holds the same regional copper, holes, windows, stiffeners and adhesive, at the sizes the
//! layouts state. `RUNMAT_FLEX_FAB_OUT=<dir>` also writes the sets there.

use super::*;
use crate::readback::{self, area, differing, Image, P};
use runmat_circuit::fab::set::{fabrication, FabRequest};
use std::collections::BTreeMap;

struct Set {
    name: String,
    files: BTreeMap<String, String>,
    ipc: readback::Ipc,
}

impl Set {
    fn of(text: &str) -> Set {
        let mut board = read(text).board.expect("a board");
        let (mut rules, _) = BoardRules::for_board(&board);
        rules.rebuild(&BoardGraph::new(&board, &[]));
        fill_zones(&mut board, &rules, &[]);
        let files = fabrication(&board, &[], &BTreeMap::new(), &FabRequest::default());
        if let Ok(dir) = std::env::var("RUNMAT_FLEX_FAB_OUT") {
            for (p, t) in &files {
                let f = std::path::PathBuf::from(&dir).join(&board.name).join(p);
                std::fs::create_dir_all(f.parent().unwrap()).unwrap();
                std::fs::write(f, t).unwrap();
            }
            use runmat_circuit::fab::{drawing, preview::drawing_svg};
            let sheet = drawing::SheetText::default();
            let fold = drawing::fold_drawing(&board, &sheet).unwrap();
            for (which, d) in [
                ("fab", drawing::fabrication_drawing(&board, &sheet)),
                ("fold", fold),
            ] {
                let f = std::path::PathBuf::from(&dir).join(format!("{}-{which}.svg", board.name));
                std::fs::write(f, drawing_svg(&d)).unwrap();
            }
        }
        let ipc = readback::ipc2581(&files[&format!("ipc2581/{}.xml", board.name)]);
        Set {
            name: board.name.clone(),
            files,
            ipc,
        }
    }
    fn gerber(&self, layer: &str) -> Image {
        readback::gerber(&self.files[&format!("gerber/{}-{layer}.gbr", self.name)])
    }
    fn odb(&self, layer: &str) -> Image {
        let f = format!("odb/{0}/steps/pcb/layers/{layer}/features", self.name);
        readback::odb_features(self.files.get(&f).unwrap_or_else(|| {
            let known: Vec<&String> = self.files.keys().filter(|k| k.starts_with("odb")).collect();
            panic!("no {f} in {known:#?}")
        }))
    }
    fn regions(&self) -> serde_json::Value {
        let f = format!("gerber/{}-regions.json", self.name);
        serde_json::from_str(&self.files[&f]).unwrap()
    }
    /// The layer in all three formats holds `want` mm² in the window, and the same points.
    fn same(&self, layers: [&str; 3], (low, high): (P, P), want: f64) {
        let g = self.gerber(layers[0]);
        let o = self.odb(layers[1]);
        let i = &self.ipc.layers[layers[2]];
        let a = area(&g, low, high);
        assert!(
            (a - want).abs() <= 0.004 * want.max(1.0),
            "{layers:?}: {a} mm², not {want}"
        );
        assert!(differing(&g, &o, low, high) < 0.03, "{layers:?} in ODB++");
        assert!(differing(&g, i, low, high) < 0.03, "{layers:?} in IPC-2581");
    }
}

const KEY: (P, P) = ((0.0, 0.0), (25.0, 5.0));

#[test]
fn the_side_key_s_copper_windows_stiffener_and_psa_agree_in_every_format() {
    let s = Set::of(SIDE_KEY_LAYOUT);
    // Two 5 x 1 mm fingers, two 3 x 1.2 mm dome lands and two 0.2 mm tracks between them: a
    // track is clear of the lands from x = 5.5 to 20.
    let copper = 2.0 * 5.0 + 2.0 * 3.6 + 2.0 * 0.2 * 14.5;
    s.same(["F_Cu", "top", "F.Cu"], KEY, copper);
    // The film is the whole board less its two windows; ODB++ draws the windows themselves.
    let windows = 4.0 * 4.0 + 3.4 * 3.4;
    let film = s.gerber("F_Coverlay");
    let (low, high) = KEY;
    assert!((area(&film, low, high) - (125.0 - windows)).abs() < 0.3);
    let odb = s.odb("f_coverlay");
    assert!((area(&odb, low, high) - windows).abs() < 0.1);
    assert!((differing(&film, &odb, low, high) - 125.0).abs() < 0.05);
    let ipc = &s.ipc.layers["F.Coverlay"];
    assert!(differing(&film, ipc, low, high) < 0.03);
    s.same(
        ["B_Stiffener_tongue", "stiffener_tongue", "STIFFENER_tongue"],
        KEY,
        30.0,
    );
    s.same(
        ["B_Adhesive_tongue", "adhesive_tongue", "ADHESIVE_tongue"],
        KEY,
        30.0,
    );
    s.same(
        ["B_Adhesive_mount", "adhesive_mount", "ADHESIVE_mount"],
        KEY,
        35.0,
    );
    // A tape has no plate, and a board all under coverlay has no solder mask file.
    let names: Vec<&String> = s
        .files
        .keys()
        .filter(|k| k.starts_with("gerber/"))
        .collect();
    let none = |w: &str| !names.iter().any(|n| n.contains(w));
    assert!(none("Stiffener_mount") && none("_Mask"), "{names:?}");
    // The tape is pressure sensitive, the stiffener's adhesive isn't, and each format says so
    // where it can.
    let matrix = readback::matrix(&s.files["odb/side_key/matrix/matrix"]);
    let kind = |name: &str| {
        let row = matrix.iter().find(|r| r["NAME"] == name).unwrap();
        (
            row["TYPE"].as_str(),
            row.get("ADD_TYPE").map(String::as_str),
        )
    };
    assert_eq!(kind("ADHESIVE_MOUNT"), ("MASK", Some("PSA")));
    assert_eq!(
        kind("STIFFENER_TONGUE"),
        ("MASK", Some("POLYIMIDE_STIFFENER"))
    );
    assert_eq!(kind("F_COVERLAY"), ("SOLDER_MASK", Some("COVERLAY")));
    assert_eq!(kind("TOP"), ("SIGNAL", Some("SIGNAL_FLEX")));
    let tapes = &s.regions()["stiffeners"];
    assert_eq!(tapes[1]["adhesive"]["pressureSensitive"], true);
    assert_eq!(tapes[0]["adhesive"]["pressureSensitive"], false);
    assert_eq!(tapes[0]["finishedThickness"]["nominal"], 0.3);
}

const TAIL: (P, P) = ((20.0, 7.0), (50.0, 13.0));

#[test]
fn the_rigid_flex_board_s_regions_agree_in_every_format() {
    let s = Set::of(RIGID_FLEX_LAYOUT);
    // Three tracks cross the tail on the upper inner foil.
    s.same(
        ["In1_Cu", "inner1", "In1.Cu"],
        TAIL,
        30.0 * (1.2 + 0.15 + 0.15),
    );
    let whole = ((0.0, 0.0), (80.0, 20.0));
    for l in [
        ["F_Cu", "top", "F.Cu"],
        ["In1_Cu", "inner1", "In1.Cu"],
        ["In2_Cu", "inner2", "In2.Cu"],
        ["B_Cu", "bottom", "B.Cu"],
    ] {
        let want = area(&s.gerber(l[0]), whole.0, whole.1);
        s.same(l, whole, want);
    }
    // The outer foils stop at the islands.
    for layer in ["F_Cu", "B_Cu"] {
        assert_eq!(area(&s.gerber(layer), TAIL.0, TAIL.1), 0.0, "{layer}");
        assert_eq!(area(&s.gerber(layer), (70.0, 6.0), (80.0, 14.0)), 0.0);
    }
    assert!(
        area(&s.gerber("In2_Cu"), TAIL.0, TAIL.1) > 100.0,
        "the shield"
    );

    // No mask is on a tail, so its opening covers it; on an island only the lands are open.
    let mask = s.gerber("F_Mask");
    assert!((area(&mask, TAIL.0, TAIL.1) - 180.0).abs() < 0.1);
    assert!(area(&mask, (0.5, 0.5), (19.5, 19.5)) < 6.0);
    assert!(differing(&mask, &s.odb("top_mask"), whole.0, whole.1) < 0.1);
    assert!(differing(&mask, &s.ipc.layers["MASK_TOP"], whole.0, whole.1) < 0.1);
    // Paste goes on the islands' lands, not on the tail's fingers' far side.
    assert_eq!(area(&s.gerber("B_Paste"), whole.0, whole.1), 0.0);

    // The film reaches 0.5 mm into each island all round a tail's end, with round corners, and
    // is open over the plug's fingers.
    let film = s.gerber("F_Coverlay");
    let corner = 0.25 * (1.0 - std::f64::consts::FRAC_PI_4);
    let reach = 0.5 * (7.0 + 7.0 + 9.0) - 6.0 * corner;
    let got = area(&film, whole.0, whole.1);
    assert!(
        (got - (180.0 + 80.0 + reach - 4.5 * 7.0)).abs() < 0.05,
        "{got}"
    );
    assert!(differing(&film, &s.ipc.layers["F.Coverlay"], whole.0, whole.1) < 0.1);
    let clear = s.odb("f_coverlay");
    let board = 2.0 * 400.0 + 180.0 + 80.0;
    assert!((area(&clear, whole.0, whole.1) - (board - got)).abs() < 0.5);
    s.same(
        [
            "B_Stiffener_backing",
            "stiffener_backing",
            "STIFFENER_backing",
        ],
        whole,
        48.0,
    );

    // One plated hole, in every format, through all four foils of its island.
    let drl = readback::excellon(&s.files["drill/camera_tail-PTH-1-4.drl"]);
    assert_eq!(drl, vec![((10.0, 8.2), 0.3)]);
    let holes: Vec<_> = s.ipc.holes.values().flatten().collect();
    assert_eq!(holes.len(), 1);
    assert_eq!((holes[0].0, holes[0].1), ((10.0, 8.2), 0.3));
    let odb = s.odb("drill_1-4");
    assert!((area(&odb, (9.5, 7.7), (10.5, 8.7)) - 0.0707).abs() < 0.01);
}

#[test]
fn every_format_gives_each_region_its_own_layers_in_order() {
    let s = Set::of(RIGID_FLEX_LAYOUT);
    let tail = [
        "F.Coverlay",
        "F.Coverlay adhesive",
        "In1.Cu",
        "base",
        "In2.Cu",
        "B.Coverlay adhesive",
        "B.Coverlay",
    ];
    let rigid = [
        "F.Mask", "F.Cu", "bond 1", "In1.Cu", "base", "In2.Cu", "bond 2", "B.Cu", "B.Mask",
    ];
    let list = s.regions();
    let regions = list["regions"].as_array().unwrap();
    let names: Vec<&str> = regions
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["link", "plug", "rigid"]);
    for r in regions {
        let layers: Vec<&str> = r["layers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["name"].as_str().unwrap())
            .collect();
        let sum: f64 = r["layers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["thickness"].as_f64().unwrap())
            .sum();
        assert!((sum - r["thickness"].as_f64().unwrap()).abs() < 1e-9);
        if r["flexible"] == true {
            assert_eq!(layers, tail);
            assert!(r["drills"].as_array().unwrap().is_empty());
        } else {
            assert_eq!(layers, rigid);
            assert_eq!(r["drills"][0]["file"], "../drill/camera_tail-PTH-1-4.drl");
            assert_eq!(r["drills"][0]["throughRegion"], true);
        }
        // Every file it names was written.
        for l in r["layers"].as_array().unwrap() {
            if let Some(f) = l["file"].as_str() {
                assert!(s.files.contains_key(&format!("gerber/{f}")), "{f}");
            }
        }
    }
    assert_eq!(list["bends"][1]["step"], 2);
    assert_eq!(list["bends"][1]["insideFace"], "bottom");

    // ODB++: a zone lists the matrix IDs of its layers.
    let matrix = readback::matrix(&s.files["odb/camera_tail/matrix/matrix"]);
    let zones = &s.files["odb/camera_tail/steps/pcb/zones"];
    let zone = |name: &str| -> Vec<String> {
        let at = zones.find(&format!("ZONE {name};")).unwrap();
        let ids = zones[at..].lines().nth(1).unwrap();
        ids.strip_prefix("LYR ")
            .unwrap()
            .split(' ')
            .map(|id| {
                let mut rows = matrix
                    .iter()
                    .filter(|r| r.get("ID").is_some_and(|i| i == id));
                let row = rows.next().unwrap();
                assert!(rows.next().is_none(), "one layer per ID");
                row["NAME"].to_lowercase()
            })
            .collect()
    };
    let want = [
        "f_coverlay",
        "f_coverlay_adhesive",
        "inner1",
        "base",
        "inner2",
        "b_coverlay_adhesive",
        "b_coverlay",
    ];
    assert_eq!(zone("link"), want);
    assert_eq!(zone("plug"), want);
    assert_eq!(
        zone("rigid"),
        [
            "top_mask",
            "top",
            "bond_1",
            "inner1",
            "base",
            "inner2",
            "bond_2",
            "bottom",
            "bottom_mask"
        ]
    );
    assert!(zones.contains("PRP enlarge_zone 0.5 MM "), "{zones}");

    // IPC-2581: a zone names its layers and a stackup that lists the same ones.
    let xml = readback::tags(&s.files["ipc2581/camera_tail.xml"]);
    let mut stacks: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
    let mut zones: BTreeMap<String, (String, Vec<String>)> = BTreeMap::new();
    let (mut stack, mut zone, mut bends) = (String::new(), String::new(), Vec::new());
    for (name, a) in &xml {
        match name.as_str() {
            "Stackup" => stack = a["name"].clone(),
            "StackupLayer" => stacks.entry(stack.clone()).or_default().push((
                a["layerOrGroupRef"].clone(),
                a["thickness"].parse().unwrap(),
            )),
            "StackupZone" => {
                zone = a["name"].clone();
                zones.insert(zone.clone(), (a["stackupRef"].clone(), Vec::new()));
            }
            "ZoneLayer" => zones
                .get_mut(&zone)
                .unwrap()
                .1
                .push(a["layerOrGroupRef"].clone()),
            "BendArea" => bends.push((a["name"].clone(), a["sequenceNumber"].clone())),
            _ => {}
        }
    }
    assert_eq!(zones["link"].1, tail);
    assert_eq!(zones["plug"].1, tail);
    for (stack, layers) in zones.values() {
        let listed: Vec<&String> = stacks[stack].iter().map(|(n, _)| n).collect();
        assert_eq!(listed, layers.iter().collect::<Vec<_>>());
    }
    // The islands are two pieces of one construction.
    assert_eq!(zones["rigid_1"], zones["rigid_2"]);
    let thick = |s: &str| stacks[s].iter().map(|(_, t)| t).sum::<f64>();
    assert!((thick("tail") - 0.116).abs() < 1e-9 && (thick("rigid") - 0.571).abs() < 1e-9);
    assert_eq!(
        bends,
        [("first".into(), "1".into()), ("second".into(), "2".into())]
    );
}

#[test]
fn the_ipc_2581_files_validate_against_the_schema() {
    let Ok(xsd) = std::env::var("RUNMAT_IPC2581_XSD") else {
        return;
    };
    let dir = std::env::temp_dir().join(format!("runmat-flex-ipc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for text in [SIDE_KEY_LAYOUT, RIGID_FLEX_LAYOUT] {
        let s = Set::of(text);
        let f = dir.join("board.xml");
        std::fs::write(&f, &s.files[&format!("ipc2581/{}.xml", s.name)]).unwrap();
        let r = std::process::Command::new("xmllint")
            .args(["--noout", "--schema", &xsd])
            .arg(&f)
            .output()
            .expect("xmllint");
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
