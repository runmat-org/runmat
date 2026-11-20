//! Validated inputs for the UI Style presentation properties. This layer
//! neither creates a MATLAB object nor applies anything to a component.

use std::borrow::Cow;

use runmat_plot::plots::figure::{UiTableCellStyle, UiTableTextAlignment};
use runmat_value::Value;

use super::super::style::rgb8_from_name_or_token;
use crate::{builtins::plotting::plotting_error, BuiltinResult, RuntimeError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FontWeight {
    Normal,
    Bold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FontAngle {
    Normal,
    Italic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HorizontalAlignment {
    Left,
    Center,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HorizontalClipping {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Interpreter {
    Literal,
    Tex,
    Latex,
    // A requested format, not permission to open a link or execute markup.
    Html,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Icon {
    Question,
    Info,
    Success,
    Warning,
    Error,
    Hidden,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IconAlignment {
    Left,
    Right,
    Center,
    LeftMargin,
    RightMargin,
}

/// Absent fields specify no override. The literal interpreter and the hidden
/// icon are explicit values, so they remain distinct from absent fields.
#[derive(Debug, Default, PartialEq)]
struct UiStyleFields<'a> {
    background_color: Option<[f64; 3]>,
    font_color: Option<[f64; 3]>,
    font_name: Option<Cow<'a, str>>,
    font_weight: Option<FontWeight>,
    font_angle: Option<FontAngle>,
    horizontal_alignment: Option<HorizontalAlignment>,
    horizontal_clipping: Option<HorizontalClipping>,
    interpreter: Option<Interpreter>,
    icon: Option<Icon>,
    icon_alignment: Option<IconAlignment>,
}

impl<'a> UiStyleFields<'a> {
    /// The caller supplies parsed property names and retains the original
    /// arguments. No receiver or scene is mutated if validation fails.
    fn parse(pairs: &[(&str, &'a Value)]) -> BuiltinResult<Self> {
        let mut style = Self::default();
        for &(name, value) in pairs {
            match name.to_ascii_lowercase().as_str() {
                "backgroundcolor" => style.background_color = rgb("BackgroundColor", value)?,
                "fontcolor" => style.font_color = rgb("FontColor", value)?,
                "fontname" => {
                    let font = text("FontName", value)?;
                    style.font_name = (!font.is_empty()).then_some(font);
                }
                "fontweight" => {
                    style.font_weight = one_of(
                        "FontWeight",
                        value,
                        &[("normal", FontWeight::Normal), ("bold", FontWeight::Bold)],
                    )?
                }
                "fontangle" => {
                    style.font_angle = one_of(
                        "FontAngle",
                        value,
                        &[("normal", FontAngle::Normal), ("italic", FontAngle::Italic)],
                    )?
                }
                "horizontalalignment" => {
                    style.horizontal_alignment = one_of(
                        "HorizontalAlignment",
                        value,
                        &[
                            ("left", HorizontalAlignment::Left),
                            ("center", HorizontalAlignment::Center),
                            ("right", HorizontalAlignment::Right),
                        ],
                    )?
                }
                "horizontalclipping" => {
                    style.horizontal_clipping = one_of(
                        "HorizontalClipping",
                        value,
                        &[
                            ("left", HorizontalClipping::Left),
                            ("right", HorizontalClipping::Right),
                        ],
                    )?
                }
                "interpreter" => {
                    style.interpreter = one_of(
                        "Interpreter",
                        value,
                        &[
                            ("none", Interpreter::Literal),
                            ("tex", Interpreter::Tex),
                            ("latex", Interpreter::Latex),
                            ("html", Interpreter::Html),
                        ],
                    )?
                }
                "icon" => {
                    // Custom file and image inputs need an authorized asset
                    // owner and an actual UI renderer, so stay unadmitted.
                    style.icon = one_of(
                        "Icon",
                        value,
                        &[
                            ("question", Icon::Question),
                            ("info", Icon::Info),
                            ("success", Icon::Success),
                            ("warning", Icon::Warning),
                            ("error", Icon::Error),
                            ("none", Icon::Hidden),
                        ],
                    )?
                }
                "iconalignment" => {
                    style.icon_alignment = one_of(
                        "IconAlignment",
                        value,
                        &[
                            ("left", IconAlignment::Left),
                            ("right", IconAlignment::Right),
                            ("center", IconAlignment::Center),
                            ("leftmargin", IconAlignment::LeftMargin),
                            ("rightmargin", IconAlignment::RightMargin),
                        ],
                    )?
                }
                _ => return Err(plotting_error("uistyle", "uistyle: unknown Style property")),
            }
        }
        Ok(style)
    }
}

/// Prepare the style fields implemented by the existing table renderer.
/// Refuse styles the renderer cannot honor before changing a live table.
#[allow(dead_code)] // Live transaction is staged until Style handle registration.
pub(crate) fn prepare_table_style(pairs: &[(&str, &Value)]) -> BuiltinResult<UiTableCellStyle> {
    let fields = UiStyleFields::parse(pairs)?;
    if fields.font_name.is_some()
        || fields.font_weight.is_some()
        || fields.font_angle.is_some()
        || fields.horizontal_clipping.is_some()
        || fields.interpreter.is_some()
        || fields.icon.is_some()
        || fields.icon_alignment.is_some()
    {
        return Err(plotting_error(
            "addStyle",
            "addStyle: the selected table renderer only supports background color, font color, and horizontal alignment",
        ));
    }
    Ok(UiTableCellStyle {
        background: fields.background_color,
        foreground: fields.font_color,
        alignment: fields
            .horizontal_alignment
            .map(|alignment| match alignment {
                HorizontalAlignment::Left => UiTableTextAlignment::Left,
                HorizontalAlignment::Center => UiTableTextAlignment::Center,
                HorizontalAlignment::Right => UiTableTextAlignment::Right,
            }),
    })
}

fn one_of<P: Copy>(
    property: &str,
    value: &Value,
    allowed: &[(&str, P)],
) -> BuiltinResult<Option<P>> {
    let text = text(property, value)?;
    if text.is_empty() {
        return Ok(None);
    }
    allowed
        .iter()
        .find_map(|(name, candidate)| text.eq_ignore_ascii_case(name).then_some(*candidate))
        .map(Some)
        .ok_or_else(|| invalid_property(property, "a documented Style option"))
}

fn text<'a>(property: &str, value: &'a Value) -> BuiltinResult<Cow<'a, str>> {
    let text = match value {
        Value::String(text) => text.as_str().map(Cow::Borrowed),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.data()[0].as_str().map(Cow::Borrowed)
        }
        Value::CharArray(array) if array.shape() == [0, 0] => Some(Cow::Borrowed("")),
        Value::CharArray(array) if matches!(array.shape(), [1, _]) => {
            array
                .validate_layout()
                .map_err(|_| invalid_property(property, "a valid character row"))?;
            array
                .try_row_string()
                .map_err(|_| invalid_property(property, "a valid UTF-16 character row"))?
                .map(Cow::Owned)
        }
        _ => None,
    };
    text.ok_or_else(|| invalid_property(property, "a nonmissing text scalar or character row"))
}

fn rgb(property: &str, value: &Value) -> BuiltinResult<Option<[f64; 3]>> {
    let invalid = || invalid_property(property, "[], a color name or hex code, or a unit RGB row");
    match value {
        Value::Tensor(tensor) if tensor.shape() == [0, 0] && tensor.is_empty() => Ok(None),
        Value::Tensor(tensor) if tensor.shape() == [1, 3] && tensor.len() == 3 => {
            let rgb = [0, 1, 2].map(|index| {
                tensor
                    .numeric_value_at(index)
                    .expect("validated RGB triplet length")
                    .to_f64()
            });
            if rgb.iter().all(|value| (0.0..=1.0).contains(value)) {
                Ok(Some(rgb))
            } else {
                Err(invalid())
            }
        }
        Value::Tensor(_) => Err(invalid()),
        _ => {
            let text = text(property, value)?;
            if text
                .strip_prefix('#')
                .is_some_and(|hex| !hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
            {
                return Err(invalid());
            }
            rgb8_from_name_or_token(&text)
                .map(|rgb| Some(rgb.map(|channel| f64::from(channel) / 255.0)))
                .ok_or_else(invalid)
        }
    }
}

fn invalid_property(property: &str, requirement: &str) -> RuntimeError {
    plotting_error(
        "uistyle",
        format!("uistyle: {property} must be {requirement}"),
    )
}

#[test]
fn ui_style_validates_properties_without_dispatch_or_asset_io() {
    use runmat_value::{CharArray, Tensor};

    assert_eq!(UiStyleFields::parse(&[]).unwrap(), UiStyleFields::default());
    let font = Value::CharArray(CharArray::new_row("Ångström"));
    let color = Value::Tensor(Tensor::new(vec![0.25, 0.1, 1.0], vec![1, 3]).unwrap());
    let pairs = &[
        ("BackgroundColor", &Value::from("#f80")),
        ("FontColor", &color),
        ("FontName", &font),
        ("FontWeight", &Value::from("bold")),
        ("FontAngle", &Value::from("italic")),
        ("HorizontalAlignment", &Value::from("center")),
        ("HorizontalClipping", &Value::from("left")),
        ("Interpreter", &Value::from("html")),
        ("Icon", &Value::from("none")),
        ("IconAlignment", &Value::from("rightmargin")),
    ];
    let values = UiStyleFields::parse(pairs).unwrap();
    assert_eq!(
        values,
        UiStyleFields {
            background_color: Some([1.0, 136.0 / 255.0, 0.0]),
            font_color: Some([0.25, 0.1, 1.0]),
            font_name: Some(Cow::Borrowed("Ångström")),
            font_weight: Some(FontWeight::Bold),
            font_angle: Some(FontAngle::Italic),
            horizontal_alignment: Some(HorizontalAlignment::Center),
            horizontal_clipping: Some(HorizontalClipping::Left),
            interpreter: Some(Interpreter::Html),
            icon: Some(Icon::Hidden),
            icon_alignment: Some(IconAlignment::RightMargin),
        }
    );
    let color_clear = Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap());
    let empty = Value::CharArray(CharArray::new_row(""));
    assert_eq!(
        UiStyleFields::parse(&[("FontColor", &color_clear), ("Icon", &empty)]).unwrap(),
        UiStyleFields::default()
    );
    let column = Value::Tensor(Tensor::new(vec![0.25, 0.1, 1.0], vec![3, 1]).unwrap());
    for (name, value) in [
        ("FontColor", column),
        ("BackgroundColor", Value::from("#+12345")),
        ("FontWeight", Value::from("light")),
        ("HorizontalClipping", Value::from("center")),
        ("Icon", Value::from("https://example.invalid/icon.png")),
        ("Interpreter", Value::from("javascript")),
        ("FontSize", Value::Num(20.0)),
    ] {
        assert!(UiStyleFields::parse(&[(name, &value)]).is_err(), "{name}");
    }
}
