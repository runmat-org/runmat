//! Materials and lamination.

use super::*;

#[test]
fn a_one_sided_flex_keeps_its_base_film() {
    let b = board(SIDE_KEY_LAYOUT, &[]);
    let s = &b.stackup;
    assert_eq!(s.copper_count(), 1);
    let last = s.layers.last().unwrap();
    assert_eq!(last.role(), Some(DielectricRole::Core));
    assert_eq!(last.material, Material::polyimide());
    assert_eq!(s.thickness(), mm(0.07));
    let made = Stackup::flex(1, 0.5, mm(0.025));
    let below = made.copper_index(0).unwrap() + 1;
    assert_eq!(made.layers[below].role(), Some(DielectricRole::Core));
    assert_eq!(made.layers.len(), below + 1);
}

#[test]
fn a_battery_tail_counts_plating_and_cured_adhesive() {
    let text = r#"layout battery {
        stackup flex {
            finish = ENIG
            flexible = true
            lamination = [["top adhesive", "bottom adhesive"]]
            layer top = { kind = coverlay, thickness = 0.025 mm, material = polyimide }
            layer "top adhesive" = { kind = adhesive, thickness = 0.03 mm, tolerance = 0.005 mm, material = acrylic_adhesive }
            layer "F.Cu" = { kind = copper, thickness = 0.07 mm, weight = 1, foil = rolled_annealed, plating = 0.035 mm, material = copper }
            layer base = { kind = core, thickness = 0.025 mm, material = polyimide }
            layer "B.Cu" = { kind = copper, thickness = 0.07 mm, weight = 1, foil = rolled_annealed, plating = 0.035 mm, material = copper }
            layer "bottom adhesive" = { kind = adhesive, thickness = 0.03 mm, tolerance = 0.005 mm, material = acrylic_adhesive }
            layer bottom = { kind = coverlay, thickness = 0.025 mm, material = polyimide }
        }
        bend fold = { from = [15, 0] mm, to = [15, 5] mm, radius = 2.849 mm, angle = 180 deg, duty = install }
        folding = { fixed = [1, 1] mm }
        outline = [[0, 0], [30, 0], [30, 5], [0, 5]] mm
    }"#;
    let b = board(text, &[]);
    assert_eq!(b.stackup.thickness(), mm(0.275));
    assert_eq!(b.stackup.max_thickness(), mm(0.285));
    // 10 × 0.285 mm: the tolerance counts.
    let f = assert_only(&found(text, &[]), "bend-radius");
    assert_eq!(f.required, Some(mm(2.85) as f64));
    assert_clean(&found(text, &[("2.849 mm", "2.85 mm")]));
    // A press that misses a bonding layer.
    let f = found(
        text,
        &[("2.849", "2.85"), (", \"bottom adhesive\"]]", "]]")],
    );
    assert_only(&f, "lamination");
}

#[test]
fn dielectric_loss_follows_frequency_inside_its_data() {
    let text = edited(
        SIDE_KEY_LAYOUT,
        &[(
            "layer base = { kind = core, thickness = 0.025 mm, material = polyimide }",
            "layer base = { kind = core, thickness = 0.025 mm, material = { name = \"PI 25\", dk = 3.4, df = 0.003, conductivity = 0, k_inplane = 0.2, k_through = 0.12, density = 1420, cp = 1090, cte_ppm = 20, loss = [{ hz = 1e9, dk = 3.4, df = 0.002 }, { hz = 1e11, dk = 3.2, df = 0.006 }], source = \"Supplier data sheet\", temperature = [-40 degC, 125 degC] } }",
        )],
    );
    let b = board(&text, &[]);
    let m = &b.stackup.layers[3].material;
    let (dk, df) = m.dielectric_at(1e10).unwrap();
    assert!((dk - 3.3).abs() < 1e-9 && (df - 0.004).abs() < 1e-9);
    assert_eq!(m.dielectric_at(1e9), Some((3.4, 0.002)));
    assert_eq!(m.dielectric_at(0.99e9), None);
    let d = diagnostics(&text.replace("hz = 1e11", "hz = 1e8"));
    assert!(
        d.iter().any(|(_, m)| m.contains("rising frequency")),
        "{d:?}"
    );
}
