//! Session-issued Style objects and their validated presentation properties.

use std::borrow::Cow;

use runmat_plot::plots::figure::{
    UiTableCellStyle, UiTableFontAngle, UiTableFontWeight, UiTableHorizontalClipping, UiTableIcon,
    UiTableIconAlignment, UiTablePresentation, UiTableTextAlignment,
};
use runmat_value::{ObjectInstance, UnboundedObjectBuilder, Value};

use super::super::style::rgb_from_name_or_token;
use crate::builtins::plotting::{coordinate_admission::CoordinateWork, plotting_error};
use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult, RuntimeError};
use runmat_plot::plots::text_markup::TextInterpreter;
use runmat_types::standard::UI_STYLE;

#[path = "ui_style/icon_array.rs"]
mod icon_array;
#[path = "ui_style/icon_file.rs"]
mod icon_file;
#[path = "ui_style/icon_svg.rs"]
mod icon_svg;
use icon_array::IconArray;
use icon_file::IconFile;

const MAX_STYLE_TEXT_BYTES: usize = 1024;
const MAX_STYLE_ARGUMENT_PAIRS: usize = 32;

fn canonical_property(name: &str) -> Option<&'static str> {
    [
        "BackgroundColor",
        "FontColor",
        "FontName",
        "FontWeight",
        "FontAngle",
        "HorizontalAlignment",
        "HorizontalClipping",
        "Interpreter",
        "Icon",
        "IconAlignment",
    ]
    .into_iter()
    .find(|key| key.eq_ignore_ascii_case(name))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HorizontalAlignment {
    Left,
    Center,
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

#[derive(Debug, PartialEq)]
enum StyleIcon<'a> {
    Status(UiTableIcon),
    Image(IconArray<'a>),
    File(IconFile<'a>),
}

/// Absent fields specify no override. The literal interpreter and the hidden
/// icon are explicit values, so they remain distinct from absent fields.
#[derive(Debug, Default, PartialEq)]
struct UiStyleFields<'a> {
    background_color: Option<[f64; 3]>,
    font_color: Option<[f64; 3]>,
    font_name: Option<Cow<'a, str>>,
    font_weight: Option<UiTableFontWeight>,
    font_angle: Option<UiTableFontAngle>,
    horizontal_alignment: Option<HorizontalAlignment>,
    horizontal_clipping: Option<UiTableHorizontalClipping>,
    interpreter: Option<Interpreter>,
    icon: Option<StyleIcon<'a>>,
    icon_alignment: Option<UiTableIconAlignment>,
}

/// Icon: '' for none, a predefined status name, an image file name, or an
/// m-by-n or m-by-n-by-3 image array.
fn parse_icon<'a>(
    value: &'a Value,
    work: &CoordinateWork<'_>,
) -> BuiltinResult<Option<StyleIcon<'a>>> {
    Ok(match value {
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            let name = text("Icon", value)?;
            if name.is_empty() {
                None
            } else if let Some((_, status)) = [
                ("question", UiTableIcon::Question),
                ("info", UiTableIcon::Info),
                ("success", UiTableIcon::Success),
                ("warning", UiTableIcon::Warning),
                ("error", UiTableIcon::Error),
                ("none", UiTableIcon::Hidden),
            ]
            .into_iter()
            .find(|(status_name, _)| name.eq_ignore_ascii_case(status_name))
            {
                Some(StyleIcon::Status(status))
            } else {
                Some(StyleIcon::File(IconFile::parse(name)?))
            }
        }
        _ => {
            let image = IconArray::parse(value, work)?;
            image.validate(work)?;
            Some(StyleIcon::Image(image))
        }
    })
}

/// The shared Icon ingress for components outside tables (uibutton Icon).
/// Parses and prepares an Icon value the same way `uistyle` does: files are
/// read through the selected filesystem and decoded to bounded pixels.
/// Returns `None` for ''.
pub(crate) async fn prepare_icon(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    value: &Value,
) -> BuiltinResult<Option<UiTableIcon>> {
    match parse_icon(value, work)? {
        None => Ok(None),
        Some(StyleIcon::Status(icon)) => Ok(Some(icon)),
        Some(StyleIcon::Image(image)) => image.prepare(work).map(Some),
        Some(StyleIcon::File(file)) => file
            .prepare(runtime, work, &|| work.check())
            .await
            .map(Some),
    }
}

impl<'a> UiStyleFields<'a> {
    /// The caller supplies parsed property names and retains the original
    /// arguments. No receiver or scene is mutated if validation fails.
    fn parse(pairs: &[(&str, &'a Value)], work: &CoordinateWork<'_>) -> BuiltinResult<Self> {
        let mut style = Self::default();
        for &(name, value) in pairs {
            match canonical_property(name) {
                Some("BackgroundColor") => style.background_color = rgb("BackgroundColor", value)?,
                Some("FontColor") => style.font_color = rgb("FontColor", value)?,
                Some("FontName") => {
                    let font = text("FontName", value)?;
                    if font.len() > UiTablePresentation::MAX_FONT_NAME_BYTES {
                        return Err(invalid_property("FontName", "a bounded font family name"));
                    }
                    style.font_name = (!font.is_empty()).then_some(font);
                }
                Some("FontWeight") => {
                    style.font_weight = one_of(
                        "FontWeight",
                        value,
                        &[
                            ("normal", UiTableFontWeight::Normal),
                            ("bold", UiTableFontWeight::Bold),
                        ],
                    )?
                }
                Some("FontAngle") => {
                    style.font_angle = one_of(
                        "FontAngle",
                        value,
                        &[
                            ("normal", UiTableFontAngle::Normal),
                            ("italic", UiTableFontAngle::Italic),
                        ],
                    )?
                }
                Some("HorizontalAlignment") => {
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
                Some("HorizontalClipping") => {
                    style.horizontal_clipping = one_of(
                        "HorizontalClipping",
                        value,
                        &[
                            ("left", UiTableHorizontalClipping::Left),
                            ("right", UiTableHorizontalClipping::Right),
                        ],
                    )?
                }
                Some("Interpreter") => {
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
                Some("Icon") => style.icon = parse_icon(value, work)?,
                Some("IconAlignment") => {
                    style.icon_alignment = one_of(
                        "IconAlignment",
                        value,
                        &[
                            ("left", UiTableIconAlignment::Left),
                            ("right", UiTableIconAlignment::Right),
                            ("center", UiTableIconAlignment::Center),
                            ("leftmargin", UiTableIconAlignment::LeftMargin),
                            ("rightmargin", UiTableIconAlignment::RightMargin),
                        ],
                    )?
                }
                _ => return Err(plotting_error("uistyle", "uistyle: unknown Style property")),
            }
        }
        Ok(style)
    }
}

/// Staged constructor/property-edit boundary. The resulting immutable object
/// preserves whether property values were specified. `uistyle` calls this.
pub(crate) fn construct(
    runtime: &RuntimeContext,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let work = CoordinateWork::admit(Some(runtime), "uistyle")?;
    // Name=Value lowers to the same alternating value view as 'Name', Value.
    if runmat_builtins::UISTYLE_DESCRIPTOR
        .option_names(0, args.len())
        .is_none()
        || args.len() / 2 > MAX_STYLE_ARGUMENT_PAIRS
    {
        return Err(plotting_error(
            "uistyle",
            "uistyle: expected a bounded list of name-value property pairs",
        ));
    }
    let pairs = args
        .chunks_exact(2)
        .map(|pair| {
            let name = text("property name", pair.get(0).expect("property pair"))?;
            let name = canonical_property(&name)
                .ok_or_else(|| plotting_error("uistyle", "uistyle: unknown Style property"))?;
            Ok((name, pair.get(1).expect("property pair")))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    materialize_with_work(runtime, &work, None, &pairs)
}

#[cfg(test)]
pub(crate) fn materialize(
    runtime: &RuntimeContext,
    original: Option<&Value>,
    pairs: &[(&str, &Value)],
) -> BuiltinResult<RootedValue> {
    let work = CoordinateWork::admit(Some(runtime), "uistyle")?;
    materialize_with_work(runtime, &work, original, pairs)
}

fn materialize_with_work(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    original: Option<&Value>,
    pairs: &[(&str, &Value)],
) -> BuiltinResult<RootedValue> {
    let _scope = runtime.enter();
    work.check()?;
    UiStyleFields::parse(pairs, work)?;
    let mut builder = match original {
        Some(value) => style_object(runtime, value, "uistyle")?
            .clone()
            .into_unbounded_builder()
            .map_err(|_| plotting_error("uistyle", "Style properties have a foreign owner"))?,
        None => UnboundedObjectBuilder::with_property_capacity(UI_STYLE, 10),
    };
    for &(name, value) in pairs {
        let name = canonical_property(name).expect("property name was validated");
        builder.insert(name.to_owned(), value.clone());
    }
    let style = builder
        .finish()
        .with_ui_style_issuer(runtime.session_lease());
    let result = RootedValue::in_context(Value::Object(style), runtime)?;
    work.finish(Ok(result))
}

pub(crate) fn style_object<'a>(
    runtime: &RuntimeContext,
    value: &'a Value,
    builtin: &'static str,
) -> BuiltinResult<&'a ObjectInstance> {
    let Value::Object(object) = value else {
        return Err(plotting_error(
            builtin,
            "expected an issued UI Style object",
        ));
    };
    if object.is_class(UI_STYLE)
        && object.selected_class().is_none()
        && object.ui_style_is_issued_by(&runtime.session_lease())
    {
        Ok(object)
    } else {
        Err(plotting_error(
            builtin,
            "Style belongs to another session or was not issued",
        ))
    }
}

/// `s.Property` on an issued Style. A property the Style does not set reads
/// as empty: `[]` for the colors and `''` for the rest. Colors read as RGB
/// triplets whichever form set them.
pub(crate) fn read_member(
    runtime: Option<&RuntimeContext>,
    object: &ObjectInstance,
    field: &str,
) -> Option<BuiltinResult<Value>> {
    if !(object.is_class(UI_STYLE) && object.selected_class().is_none()) {
        return None;
    }
    Some((|| {
        const NAME: &str = "uistyle";
        let runtime =
            runtime.ok_or_else(|| plotting_error(NAME, "Style requires its selected session"))?;
        if !object.ui_style_is_issued_by(&runtime.session_lease()) {
            return Err(plotting_error(
                NAME,
                "Style belongs to another session or was not issued",
            ));
        }
        let property = canonical_property(field).ok_or_else(|| {
            plotting_error(NAME, format!("uistyle: unknown Style property '{field}'"))
        })?;
        let is_color = matches!(property, "BackgroundColor" | "FontColor");
        Ok(match object.property(property) {
            Some(value) if is_color => match rgb(property, value)? {
                Some(rgb) => Value::Tensor(
                    runmat_value::Tensor::new_2d(rgb.to_vec(), 1, 3)
                        .map_err(|error| plotting_error(NAME, error))?,
                ),
                None => Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
            },
            Some(value) => value.clone(),
            None if is_color => Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
            None => Value::CharArray(runmat_value::CharArray::literal("")),
        })
    })())
}

/// Prepare the style fields implemented by the existing table renderer.
/// Refuse styles the renderer cannot honor before changing a live table.
pub(crate) async fn prepare_table_style(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    style: &Value,
    check_table: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<UiTableCellStyle> {
    work.check()?;
    let object = style_object(runtime, style, "addStyle")?;
    let pairs = object.properties().iter().collect::<Vec<_>>();
    let fields = UiStyleFields::parse(&pairs, work)?;
    Ok(UiTableCellStyle {
        // Cells render markup with the shared text markup layout (uilabel's).
        interpreter: fields.interpreter.map(|interpreter| match interpreter {
            Interpreter::Literal => TextInterpreter::None,
            Interpreter::Tex => TextInterpreter::Tex,
            Interpreter::Latex => TextInterpreter::Latex,
            Interpreter::Html => TextInterpreter::Html,
        }),
        background: fields.background_color,
        foreground: fields.font_color,
        font_weight: fields.font_weight,
        font_angle: fields.font_angle,
        horizontal_clipping: fields.horizontal_clipping,
        font_name: fields.font_name.as_deref().map(std::sync::Arc::from),
        icon: match fields.icon {
            Some(StyleIcon::Status(icon)) => Some(icon),
            Some(StyleIcon::Image(image)) => Some(image.prepare(work)?),
            Some(StyleIcon::File(file)) => Some(file.prepare(runtime, work, &check_table).await?),
            None => None,
        },
        icon_alignment: fields.icon_alignment,
        alignment: fields
            .horizontal_alignment
            .map(|alignment| match alignment {
                HorizontalAlignment::Left => UiTableTextAlignment::Left,
                HorizontalAlignment::Center => UiTableTextAlignment::Center,
                HorizontalAlignment::Right => UiTableTextAlignment::Right,
            }),
    })
}

fn one_of<P: Clone>(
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
        .find_map(|(name, candidate)| {
            text.eq_ignore_ascii_case(name)
                .then(|| (*candidate).clone())
        })
        .map(Some)
        .ok_or_else(|| invalid_property(property, "a documented Style option"))
}

pub(crate) fn text<'a>(property: &str, value: &'a Value) -> BuiltinResult<Cow<'a, str>> {
    let text = match value {
        Value::String(text) => text.as_str().map(Cow::Borrowed),
        Value::StringArray(array) if array.data().len() == 1 && array.validate_layout().is_ok() => {
            array.data()[0].as_str().map(Cow::Borrowed)
        }
        Value::CharArray(array) if array.shape() == [0, 0] && array.validate_layout().is_ok() => {
            Some(Cow::Borrowed(""))
        }
        Value::CharArray(array) if matches!(array.shape(), [1, length] if *length <= MAX_STYLE_TEXT_BYTES) =>
        {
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
    text.filter(|value| value.len() <= MAX_STYLE_TEXT_BYTES)
        .ok_or_else(|| {
            invalid_property(
                property,
                "a bounded nonmissing text scalar or character row",
            )
        })
}

fn rgb(property: &str, value: &Value) -> BuiltinResult<Option<[f64; 3]>> {
    let invalid = || invalid_property(property, "[], a color name or hex code, or a unit RGB row");
    match value {
        Value::Tensor(tensor) if tensor.shape() == [0, 0] && tensor.is_empty() => Ok(None),
        Value::Tensor(tensor) if tensor.shape() == [1, 3] && tensor.len() == 3 => {
            let mut rgb = [0.0; 3];
            for (index, component) in rgb.iter_mut().enumerate() {
                let scalar = tensor.numeric_value_at(index).ok_or_else(invalid)?;
                *component = scalar.materialize_f64();
            }
            if rgb.iter().all(|value| (0.0..=1.0).contains(value)) {
                Ok(Some(rgb))
            } else {
                Err(invalid())
            }
        }
        Value::Tensor(_) => Err(invalid()),
        _ => {
            let text = text(property, value)?;
            rgb_from_name_or_token(&text).map(Some).ok_or_else(invalid)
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

    let work = CoordinateWork::admit(None, "uistyle").unwrap();
    assert_eq!(
        UiStyleFields::parse(&[], &work).unwrap(),
        UiStyleFields::default()
    );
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
    let values = UiStyleFields::parse(pairs, &work).unwrap();
    assert_eq!(
        values,
        UiStyleFields {
            background_color: Some([1.0, 136.0 / 255.0, 0.0]),
            font_color: Some([0.25, 0.1, 1.0]),
            font_name: Some(Cow::Borrowed("Ångström")),
            font_weight: Some(UiTableFontWeight::Bold),
            font_angle: Some(UiTableFontAngle::Italic),
            horizontal_alignment: Some(HorizontalAlignment::Center),
            horizontal_clipping: Some(UiTableHorizontalClipping::Left),
            interpreter: Some(Interpreter::Html),
            icon: Some(StyleIcon::Status(UiTableIcon::Hidden)),
            icon_alignment: Some(UiTableIconAlignment::RightMargin),
        }
    );
    let color_clear = Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap());
    let empty = Value::CharArray(CharArray::new_row(""));
    assert_eq!(
        UiStyleFields::parse(
            &[
                ("FontColor", &color_clear),
                ("Icon", &empty),
                ("HorizontalClipping", &empty),
                ("FontName", &empty),
            ],
            &work
        )
        .unwrap(),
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
        assert!(
            UiStyleFields::parse(&[(name, &value)], &work).is_err(),
            "{name}"
        );
    }

    let image = Value::Tensor(Tensor::from_f32(vec![0.25, 0.75], vec![1, 2]).unwrap());
    let Some(StyleIcon::Image(decoded)) = UiStyleFields::parse(&[("Icon", &image)], &work)
        .unwrap()
        .icon
    else {
        panic!("expected a borrowed single-precision image");
    };
    let UiTableIcon::Raster(converted) = decoded.prepare(&work).unwrap() else {
        panic!("expected a prepared grayscale image");
    };
    assert_eq!(converted.rgba8(), &[64, 64, 64, 255, 191, 191, 191, 255]);
}
