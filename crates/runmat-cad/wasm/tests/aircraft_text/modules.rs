//! The airliner's folders: which folder holds each design, and the import each design it names
//! needs. The generators write occurrences as `use part frame as frame { … }` lines;
//! [`into_folders`] places each file, imports every design it names from its file
//! (`import { frame } from "../fuselage/frame.part"`) and writes each occurrence as
//! `instance frame : frame = { … }`, its override blocks gathered into `overrides`.

/// The folder of the design `stem` (`""` is the project root).
fn folder(stem: &str) -> &'static str {
    match stem {
        "airliner" | "airliner_skeleton" => "",
        "rivet" => "+hardware",
        "fuselage"
        | "fuselage_section"
        | "rivet_ring"
        | "nose"
        | "tail_cone"
        | "fairing"
        | "frame"
        | "stringer"
        | "skin_panel"
        | "cabin_window"
        | "aft_pressure_bulkhead"
        | "cockpit_window_front"
        | "cockpit_window_side"
        | "cockpit_window_aft" => "fuselage",
        "wing" | "rib" => "wing",
        s if s.starts_with("wing_") => "wing",
        "empennage" | "fin" | "rudder" | "stabilizer" | "elevator" => "empennage",
        "main_gear" | "nose_gear" | "gear_strut" | "axle" | "tyre" | "hub" => "landing_gear",
        "nacelle" | "cowl" | "fan" | "spinner" | "core_nozzle" | "plug" | "pylon" => "engine",
        "cabin" | "galley" | "lavatory" | "overhead_bin" | "sidewall_lining" | "ceiling_panel"
        | "floor_beam" | "floor_panel" | "seat_track" | "passenger_door" | "passenger_door_aft"
        | "overwing_exit" => "cabin",
        s if s.starts_with("seat_") => "cabin",
        "cockpit" | "cockpit_bulkhead" | "cockpit_floor" | "control_column" | "display_unit"
        | "glareshield" | "instrument_panel" | "overhead_panel" | "pedestal"
        | "pilot_seat_cushion" | "nose_lining" => "cockpit",
        "hold" | "centre_wing_box" | "gear_bay" => "cargo",
        s if s.starts_with("cargo_") || s.starts_with("hold_liner") => "cargo",
        other => panic!("no folder for the airliner design `{other}`"),
    }
}

/// Places each generated file in its folder and writes it with imports and `instance` lines.
pub fn into_folders(flat: Vec<(String, String)>) -> Vec<(String, String)> {
    flat.into_iter()
        .map(|(name, text)| {
            let stem = name.split('.').next().unwrap();
            let here = folder(stem);
            let out = with_imports(&text, here);
            let path = if here.is_empty() {
                name
            } else {
                format!("{here}/{name}")
            };
            (path, out)
        })
        .collect()
}

/// Each material's density, display color and section lining.
const MATERIALS: &[(&str, &str)] = &[
    (
        "aluminum_2024",
        "{ mass_density = 2780 kg/m^3, color = \"#c7ccd4\" }",
    ),
    (
        "aluminum_2117",
        "{ mass_density = 2700 kg/m^3, color = \"#c7ccd4\" }",
    ),
    (
        "aluminum_6061",
        "{ mass_density = 2700 kg/m^3, color = \"#c7ccd4\" }",
    ),
    (
        "aluminum_7075",
        "{ mass_density = 2810 kg/m^3, color = \"#c7ccd4\" }",
    ),
    (
        "composite",
        "{ mass_density = 1850 kg/m^3, color = \"#e0e3e6\" }",
    ),
    (
        "glass",
        "{ mass_density = 2500 kg/m^3, color = \"#8cadc759\" }",
    ),
    ("leather", "{}"),
    (
        "polycarbonate",
        "{ mass_density = 1200 kg/m^3, color = \"#e6e6e0\" }",
    ),
    (
        "rubber",
        "{ mass_density = 1200 kg/m^3, color = \"#242426\" }",
    ),
    (
        "steel_300m",
        "{ mass_density = 7850 kg/m^3, color = \"#9ea3ab\", section_lining = steel }",
    ),
    (
        "titanium",
        "{ mass_density = 4500 kg/m^3, color = \"#99999e\" }",
    ),
    ("wool_fabric", "{}"),
];

/// The materials `text` names (`material = aluminum_2024` in a part's output), in order.
fn materials_named(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (at, key) in text.match_indices("material = ") {
        let name: String = text[at + key.len()..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() && !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// The project's `materials.module`: every material the files name, each declared once.
pub fn materials(files: &[(String, String)]) -> String {
    let named: Vec<String> = files.iter().flat_map(|(_, t)| materials_named(t)).collect();
    let mut out = String::new();
    for (name, record) in MATERIALS {
        if named.iter().any(|n| n == name) {
            if !out.is_empty() {
                out.push('\n');
            }
            out += &format!("material {name} = {record}\n");
        }
    }
    for name in &named {
        assert!(
            MATERIALS.iter().any(|(m, _)| m == name),
            "no record for the material `{name}`"
        );
    }
    out
}

/// The path a file in `here` imports the design `name` of `kind` by.
fn import_path(here: &str, name: &str, kind: &str) -> String {
    let there = folder(name);
    let file = format!("{name}.{kind}");
    match (here, there) {
        (h, t) if h == t => format!("./{file}"),
        ("", t) => format!("./{t}/{file}"),
        (_, "") => format!("../{file}"),
        (_, t) => format!("../{t}/{file}"),
    }
}

fn with_imports(text: &str, here: &str) -> String {
    let mut imports: Vec<(String, String)> = Vec::new();
    let mut import = |name: &str, kind: &str| {
        let entry = (name.to_string(), import_path(here, name, kind));
        if !imports.contains(&entry) {
            imports.push(entry);
        }
    };
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut body = String::with_capacity(text.len());
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let t = line.trim_start();
        let indent = &line[..line.len() - t.len()];
        let head = ["part", "assembly"].iter().find_map(|kind| {
            let rest = t.strip_prefix(&format!("use {kind} "))?;
            let (name, rest) = rest.split_once(" as ")?;
            Some((*kind, name.to_string(), rest.trim_end().to_string()))
        });
        let Some((kind, name, rest)) = head else {
            body += line;
            i += 1;
            continue;
        };
        import(&name, kind);
        let Some(alias) = rest.strip_suffix(" {") else {
            body += &format!("{indent}instance {rest} : {name}\n");
            i += 1;
            continue;
        };
        body += &format!("{indent}instance {alias} : {name} = {{\n");
        let inner = format!("{indent}    ");
        let mut overrides: Vec<String> = Vec::new();
        i += 1;
        while i < lines.len() && !lines[i].starts_with(&format!("{indent}}}")) {
            let l = lines[i];
            if let Some(target) = l
                .strip_prefix(&format!("{inner}override "))
                .and_then(|r| r.trim_end().strip_suffix(" {"))
            {
                let mut entries = Vec::new();
                i += 1;
                while !lines[i].starts_with(&format!("{inner}}}")) {
                    entries.push(lines[i].trim().to_string());
                    i += 1;
                }
                overrides.push(format!("{target} = {{ {} }}", entries.join(", ")));
            } else {
                body += l;
            }
            i += 1;
        }
        if !overrides.is_empty() {
            body += &format!("{inner}overrides = {{\n");
            for o in overrides {
                body += &format!("{inner}    {o}\n");
            }
            body += &format!("{inner}}}\n");
        }
        body += lines.get(i).copied().unwrap_or("}\n");
        i += 1;
    }
    // Interface frames name the skeleton through its import.
    if body.contains("frame = interface, part = airliner_skeleton") {
        import("airliner_skeleton", "part");
    }
    // The materials a part names come from the project's `materials.module`.
    for material in materials_named(&body) {
        let path = if here.is_empty() {
            "./materials.module".to_string()
        } else {
            "../materials.module".to_string()
        };
        let entry = (material, path);
        if !imports.contains(&entry) {
            imports.push(entry);
        }
    }
    if imports.is_empty() {
        return body;
    }
    let mut head = String::new();
    for (name, path) in &imports {
        head += &format!("import {{ {name} }} from \"{path}\"\n");
    }
    head += "\n";
    // Above the declaration, after the comments that lead into it.
    let at = body
        .find("\nassembly ")
        .or_else(|| body.find("\npart "))
        .map_or(0, |at| at + 1);
    body.insert_str(at, &head);
    body
}
