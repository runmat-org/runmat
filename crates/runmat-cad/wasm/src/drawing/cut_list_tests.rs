//! A weldment drawing's cut-list table, from the drawn part's structural members.

use super::compile_json;
use crate::runtime::Files;
use serde_json::Value;

fn drawing(part: &str, table: &str) -> String {
    format!("import {{ {part} }} from \".\"\n\ndrawing frame {{\n    format a3 = {{ size = iso(name = A3), title_block = [] }}\n\n    sheet s1 {{\n        format = a3\n        scale = 1/1\n        projection = third_angle\n\n        view front = standard(orientation = top, model = {part}, at = [150, 150] mm, display = visible_lines)\n{table}    }}\n}}\n")
}

#[test]
fn a_cut_list_table_lists_the_drawn_weldments_members() {
    let files: Files = [("/p/frame.part".to_owned(), crate::analyze::tests::frame())].into();
    let files = crate::test_materials::with(files);
    let text = drawing(
        "frame",
        "    table cuts = cut_list(view = front, at = [20, 120] mm)\n",
    );
    let out: Value =
        serde_json::from_str(&compile_json("/p/frame.drawing", &text, &files)).unwrap();
    let table = &out["projection"]["data"]["cut_list_tables"]["cuts"];
    assert_eq!(table["rows"].as_array().map(Vec::len), Some(2), "{out}");
    assert_eq!(table["columns"][4]["title"], "Length");
    assert_eq!(table["columns"][4]["align"], "right");
    // The long sides: 200 mm between centre lines plus half the 20 mm tube at each mitre.
    assert_eq!(table["rows"][0]["cells"][4], "220.0", "{table}");
    assert_eq!(table["rows"][0]["cells"][5], "45.0°");
    assert_eq!(table["rows"][0]["feature"], "feature:members");
    assert_eq!(table["total_quantity"], 4);
    assert_eq!(
        out["diagnostics"].as_array().map(Vec::len),
        Some(0),
        "{out}"
    );
}

#[test]
fn a_cut_list_on_a_part_without_members_says_so() {
    let bracket = include_str!("../../../tests/corpus/documents/bracket.part");
    let files: Files = [("/p/bracket.part".to_owned(), bracket.to_owned())].into();
    let files = crate::test_materials::with(files);
    let text = drawing("bracket", "    table cuts = cut_list(view = front)\n");
    let out: Value =
        serde_json::from_str(&compile_json("/p/frame.drawing", &text, &files)).unwrap();
    let messages: Vec<&str> = out["projection"]["data"]["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|d| d["message"].as_str())
        .collect();
    assert!(
        messages
            .iter()
            .any(|m| m.contains("has no structural members")),
        "{out}"
    );
}

#[test]
fn a_cut_list_at_the_sheets_corner_is_told_to_take_its_standard_place() {
    let files: Files = [("/p/frame.part".to_owned(), crate::analyze::tests::frame())].into();
    let files = crate::test_materials::with(files);
    let off = |at: &str| -> Vec<String> {
        let text = drawing(
            "frame",
            &format!("    table cuts = cut_list(view = front{at})\n"),
        );
        let out: Value =
            serde_json::from_str(&compile_json("/p/frame.drawing", &text, &files)).unwrap();
        out["projection"]["data"]["layouts"]["s1"]["findings"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| f["code"] == "off_sheet" && f["item"] == "cuts")
            .map(|f| f["message"].as_str().unwrap().to_owned())
            .collect()
    };
    let told = off(", at = [0, 0] mm");
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told[0].contains("delete the table's `at`"), "{told:?}");
    let told = off(", at = [4, 4] mm");
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told[0].ends_with("; move it inside"), "{told:?}");
    assert_eq!(off(""), Vec::<String>::new());
}
