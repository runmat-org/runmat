use super::render;

fn pixel(icon: &runmat_plot::plots::figure::UiTableRasterIcon, x: usize, y: usize) -> [u8; 4] {
    let width = icon.size()[0];
    let at = (y * width + x) * 4;
    icon.rgba8()[at..at + 4].try_into().unwrap()
}

#[test]
fn svg_icons_render_at_their_size_within_the_bound() {
    let check = br##"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"><circle cx="16" cy="16" r="14" fill="#16a34a"/></svg>"##;
    let icon = render(check).unwrap();
    assert_eq!(icon.size(), [32, 32]);
    assert_eq!(pixel(&icon, 16, 16), [0x16, 0xa3, 0x4a, 255]);
    assert_eq!(
        pixel(&icon, 0, 0)[3],
        0,
        "outside the circle stays transparent"
    );

    let wide = br#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="500"><rect width="1000" height="500" fill="red"/></svg>"#;
    let icon = render(wide).unwrap();
    assert_eq!(
        icon.size(),
        [128, 64],
        "larger SVGs scale down to the bound"
    );
    assert_eq!(pixel(&icon, 64, 32), [255, 0, 0, 255]);
}

#[test]
fn svg_icon_text_uses_the_ui_font() {
    let text = br##"<svg xmlns="http://www.w3.org/2000/svg" width="48" height="28"><rect width="48" height="28" fill="#000000"/><text x="24" y="20" text-anchor="middle" font-family="sans-serif" font-size="16" fill="#ffffff">SVG</text></svg>"##;
    let icon = render(text).unwrap();
    let lit = icon
        .rgba8()
        .chunks_exact(4)
        .filter(|pixel| pixel[0] > 200)
        .count();
    assert!(lit > 20, "the text glyphs are drawn ({lit} light pixels)");
}

#[test]
fn svg_icons_follow_no_file_references_and_reject_malformed_files() {
    let linked = br#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="8" height="8"><image width="8" height="8" xlink:href="/etc/hosts"/></svg>"#;
    let icon = render(linked).unwrap();
    assert!(icon.rgba8().chunks_exact(4).all(|pixel| pixel[3] == 0));
    assert!(render(b"<svg").is_err());
    assert!(render(b"not an svg").is_err());
}
