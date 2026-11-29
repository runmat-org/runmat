//! R2026a product settings published under `matlab.*`, in reference order.
//! Sources (R2026a reference pages): matlab.fonts-settings,
//! matlab.general-settings, matlab.commandwindow-settings and
//! matlab.editor-settings. A `None` factory is a setting the page documents
//! without a factory value.

use super::{Factory, Kind, Row};

const NUMERIC_FORMATS: &[&str] = &[
    "short", "long", "shortE", "longE", "shortG", "longG", "shortEng", "longEng", "+", "bank",
    "hex", "rational",
];
const PAPER: &[&str] = &["Letter", "Legal", "Tabloid", "A2", "A3", "A4", "A5"];
const ORIENTATION: &[&str] = &["Portrait", "Landscape"];
const RESOLUTION: Kind = Kind::Integer {
    min: 36.,
    max: 2880.,
};
const POSITIVE: Kind = Kind::Integer {
    min: 1.,
    max: f64::MAX,
};
const L: Kind = Kind::Logical;
const T: Factory = Factory::Logical(true);
const F: Factory = Factory::Logical(false);

macro_rules! row {
    ($group:literal, $name:literal, $kind:expr, $factory:expr) => {
        Row {
            group: $group,
            name: $name,
            kind: $kind,
            factory: $factory,
        }
    };
}

pub(super) const ROWS: &[Row] = &[
    // matlab.fonts
    row!(
        "matlab.fonts.editor.code",
        "Name",
        Kind::Text,
        Factory::Char("Monospaced")
    ),
    row!(
        "matlab.fonts.editor.code",
        "Style",
        Kind::FontStyle,
        Factory::Char("plain")
    ),
    row!(
        "matlab.fonts.editor.code",
        "Size",
        Kind::FontSize,
        Factory::Char("14px")
    ),
    row!(
        "matlab.fonts.editor.code",
        "Color",
        Kind::Color,
        Factory::Row(&[0., 0., 0., 1.])
    ),
    row!(
        "matlab.fonts.editor.normal",
        "Name",
        Kind::Text,
        Factory::Char("SansSerif")
    ),
    row!(
        "matlab.fonts.editor.normal",
        "Style",
        Kind::FontStyle,
        Factory::Char("plain")
    ),
    row!(
        "matlab.fonts.editor.normal",
        "Size",
        Kind::FontSize,
        Factory::Char("14px")
    ),
    row!(
        "matlab.fonts.editor.normal",
        "Color",
        Kind::Color,
        Factory::Row(&[0., 0., 0., 1.])
    ),
    row!(
        "matlab.fonts.editor.heading1",
        "Name",
        Kind::Text,
        Factory::Char("SansSerif")
    ),
    row!(
        "matlab.fonts.editor.heading1",
        "Style",
        Kind::FontStyle,
        Factory::Char("bold")
    ),
    row!(
        "matlab.fonts.editor.heading1",
        "Size",
        Kind::FontSize,
        Factory::Char("20px")
    ),
    row!(
        "matlab.fonts.editor.heading1",
        "Color",
        Kind::Color,
        Factory::Row(&[60., 60., 60., 1.])
    ),
    row!(
        "matlab.fonts.editor.heading2",
        "Name",
        Kind::Text,
        Factory::Char("SansSerif")
    ),
    row!(
        "matlab.fonts.editor.heading2",
        "Style",
        Kind::FontStyle,
        Factory::Char("bold")
    ),
    row!(
        "matlab.fonts.editor.heading2",
        "Size",
        Kind::FontSize,
        Factory::Char("17px")
    ),
    row!(
        "matlab.fonts.editor.heading2",
        "Color",
        Kind::Color,
        Factory::Row(&[60., 60., 60., 1.])
    ),
    row!(
        "matlab.fonts.editor.heading3",
        "Name",
        Kind::Text,
        Factory::Char("SansSerif")
    ),
    row!(
        "matlab.fonts.editor.heading3",
        "Style",
        Kind::FontStyle,
        Factory::Char("bold")
    ),
    row!(
        "matlab.fonts.editor.heading3",
        "Size",
        Kind::FontSize,
        Factory::Char("15px")
    ),
    row!(
        "matlab.fonts.editor.heading3",
        "Color",
        Kind::Color,
        Factory::Row(&[60., 60., 60., 1.])
    ),
    row!(
        "matlab.fonts.editor.title",
        "Name",
        Kind::Text,
        Factory::Char("SansSerif")
    ),
    row!(
        "matlab.fonts.editor.title",
        "Style",
        Kind::FontStyle,
        Factory::Char("plain")
    ),
    row!(
        "matlab.fonts.editor.title",
        "Size",
        Kind::FontSize,
        Factory::Char("24px")
    ),
    row!(
        "matlab.fonts.editor.title",
        "Color",
        Kind::Color,
        Factory::Row(&[213., 80., 0., 1.])
    ),
    row!(
        "matlab.fonts.codefont",
        "Name",
        Kind::Text,
        Factory::Char("Monospaced")
    ),
    row!(
        "matlab.fonts.codefont",
        "Style",
        Kind::Integer { min: 0., max: 3. },
        Factory::Number(0.)
    ),
    row!(
        "matlab.fonts.codefont",
        "Size",
        POSITIVE,
        Factory::Number(10.)
    ),
    // matlab.general
    row!(
        "matlab.general.matfile",
        "SaveFormat",
        Kind::Choice(&["v7.3", "v7", "v6"]),
        Factory::Str("v7")
    ),
    row!("matlab.general.matfile", "EnableCompression", L, T),
    row!(
        "matlab.general.randomnumbers",
        "DefaultAlgorithm",
        Kind::Choice(&[
            "twister",
            "simdTwister",
            "combRecursive",
            "multFibonacci",
            "threefry",
            "philox"
        ]),
        Factory::Str("twister")
    ),
    row!(
        "matlab.general.randomnumbers",
        "DefaultSeed",
        Kind::Integer {
            min: 0.,
            max: 4_294_967_295.
        },
        Factory::Number(0.)
    ),
    row!("matlab.general.windows", "AutoCollapse", L, T),
    // matlab.commandwindow
    row!(
        "matlab.commandwindow",
        "NumericFormat",
        Kind::Choice(NUMERIC_FORMATS),
        Factory::Char("short")
    ),
    row!(
        "matlab.commandwindow",
        "DisplayLineSpacing",
        Kind::Choice(&["loose", "compact"]),
        Factory::Char("compact")
    ),
    row!("matlab.commandwindow", "UseEightyColumnDisplayWidth", L, F),
    // matlab.editor
    row!(
        "matlab.editor",
        "LiveScriptFormat",
        Kind::Choice(&["MLX", "M"]),
        Factory::Char("MLX")
    ),
    row!(
        "matlab.editor",
        "DefaultLineEnding",
        Kind::Choice(&["CRLF", "LF"]),
        Factory::LineEnding
    ),
    row!("matlab.editor", "UseMATLABEditor", L, T),
    row!("matlab.editor", "OtherEditor", Kind::Text, Factory::None),
    row!(
        "matlab.editor",
        "RecentFileListSize",
        POSITIVE,
        Factory::Number(8.)
    ),
    row!("matlab.editor", "ReopenFilesOnRestart", L, T),
    row!("matlab.editor", "OpenFileAtBreakpoint", L, T),
    row!("matlab.editor", "SaveFilesOnClickAway", L, T),
    row!("matlab.editor", "ReloadFilesOnChange", L, T),
    row!("matlab.editor", "AddLineTerminationOnSave", L, T),
    row!("matlab.editor", "EnableInlineStepInButtons", L, T),
    row!("matlab.editor", "OnlyStepInToUserFunctions", L, T),
    row!("matlab.editor", "AllowFigureAnimation", L, T),
    row!(
        "matlab.editor",
        "MinimumFramesForAnimation",
        Kind::Integer {
            min: 2.,
            max: 10_000.
        },
        Factory::Number(10.)
    ),
    row!("matlab.editor", "DisplayFullPath", L, T),
    row!(
        "matlab.editor.displaysettings",
        "HighlightCurrentLine",
        L,
        T
    ),
    row!(
        "matlab.editor.displaysettings",
        "HighlightCurrentLineColor",
        Kind::Rgb,
        Factory::Row(&[222., 238., 216.])
    ),
    row!(
        "matlab.editor.displaysettings",
        "ShowLineNumbers",
        L,
        Factory::None
    ),
    row!("matlab.editor.displaysettings", "DataTipsInEditMode", L, T),
    row!(
        "matlab.editor.displaysettings",
        "ShowOpenAsLiveScriptBanner",
        L,
        T
    ),
    row!(
        "matlab.editor.displaysettings",
        "ShowWelcomeToLiveEditorBanner",
        L,
        T
    ),
    row!(
        "matlab.editor.displaysettings",
        "DisableResetZoomKeyboardShortcut",
        L,
        F
    ),
    row!("matlab.editor.displaysettings", "EnableZoomOnScroll", L, T),
    row!(
        "matlab.editor.displaysettings",
        "EnableSingleFileZoom",
        L,
        F
    ),
    row!(
        "matlab.editor.displaysettings",
        "EnableInlineOutputFocus",
        L,
        T
    ),
    row!(
        "matlab.editor.displaysettings",
        "AutomaticBulletedList",
        L,
        T
    ),
    row!(
        "matlab.editor.displaysettings",
        "AutomaticNumberedList",
        L,
        T
    ),
    row!("matlab.editor.displaysettings.linelimit", "ShowLine", L, T),
    row!(
        "matlab.editor.displaysettings.linelimit",
        "LineColumn",
        POSITIVE,
        Factory::Number(75.)
    ),
    row!(
        "matlab.editor.displaysettings.linelimit",
        "LineWidth",
        POSITIVE,
        Factory::Number(1.)
    ),
    row!(
        "matlab.editor.displaysettings.linelimit",
        "LineColor",
        Kind::Rgb,
        Factory::Row(&[204., 204., 204.])
    ),
    row!(
        "matlab.editor.tab",
        "TabSize",
        POSITIVE,
        Factory::Number(4.)
    ),
    row!(
        "matlab.editor.tab",
        "IndentSize",
        POSITIVE,
        Factory::Number(4.)
    ),
    row!("matlab.editor.tab", "InsertSpaces", L, T),
    row!("matlab.editor.tab", "EmacsStyle", L, T),
    row!("matlab.editor.indent", "SmartIndentEntireDocument", L, F),
    row!("matlab.editor.indent", "PadEmptyLines", L, F),
    row!("matlab.editor.indent", "RemoveAutomaticWhitespace", L, T),
    row!(
        "matlab.editor.language.matlab",
        "EnableSyntaxHighlighting",
        L,
        T
    ),
    row!(
        "matlab.editor.language.matlab",
        "EnableVariableAndFunctionRenaming",
        L,
        T
    ),
    row!(
        "matlab.editor.language.matlab",
        "SmartIndentWhileTyping",
        Kind::Choice(&["SmartIndent", "NoIndent"]),
        Factory::Char("SmartIndent")
    ),
    row!(
        "matlab.editor.language.matlab",
        "FunctionIndentingFormat",
        Kind::Choice(&[
            "MixedFunctionIndent",
            "AllFunctionIndent",
            "ClassicFunctionIndent"
        ]),
        Factory::Char("MixedFunctionIndent")
    ),
    row!(
        "matlab.editor.language.matlab.comments",
        "MaxWidth",
        POSITIVE,
        Factory::Number(75.)
    ),
    row!(
        "matlab.editor.language.matlab.comments",
        "FromCommentStart",
        L,
        T
    ),
    row!(
        "matlab.editor.language.matlab.comments",
        "WrapAutomatically",
        L,
        T
    ),
    row!(
        "matlab.editor.language.markdown",
        "EnableSyntaxHighlighting",
        L,
        T
    ),
    row!("matlab.editor.language.markdown", "ShowPreview", L, T),
    row!(
        "matlab.editor.language.markdown",
        "HeadingColor",
        Kind::Rgb,
        Factory::Row(&[192., 76., 11.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "HorizontalRuleColor",
        Kind::Rgb,
        Factory::Row(&[192., 76., 11.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "BoldColor",
        Kind::Rgb,
        Factory::Row(&[14., 0., 255.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "ItalicColor",
        Kind::Rgb,
        Factory::Row(&[14., 0., 255.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "ListColor",
        Kind::Rgb,
        Factory::Row(&[14., 0., 255.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "CodeBlockColor",
        Kind::Rgb,
        Factory::Row(&[14., 0., 255.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "CommentColor",
        Kind::Rgb,
        Factory::Row(&[0., 128., 19.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "BlockQuoteColor",
        Kind::Rgb,
        Factory::Row(&[0., 128., 19.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "LinkColor",
        Kind::Rgb,
        Factory::Row(&[17., 113., 190.])
    ),
    row!(
        "matlab.editor.language.markdown",
        "HtmlColor",
        Kind::Rgb,
        Factory::Row(&[17., 113., 190.])
    ),
    row!("matlab.editor.codefolding", "EnableCodeFolding", L, T),
    row!("matlab.editor.codefolding", "FoldArgumentsBlocks", L, F),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldArgumentsBlocks",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldComments", L, F),
    row!("matlab.editor.codefolding", "InitiallyFoldComments", L, F),
    row!("matlab.editor.codefolding", "FoldBlockComments", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldBlockComments",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldClassCode", L, T),
    row!("matlab.editor.codefolding", "InitiallyFoldClassCode", L, F),
    row!(
        "matlab.editor.codefolding",
        "FoldClassEnumerationBlocks",
        L,
        T
    ),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldClassEnumerationBlocks",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldClassEventBlocks", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldClassEventBlocks",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldClassMethodBlocks", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldClassMethodBlocks",
        L,
        F
    ),
    row!(
        "matlab.editor.codefolding",
        "FoldClassPropertiesBlocks",
        L,
        T
    ),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldClassPropertiesBlocks",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldForAndParforBlocks", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldForAndParforBlocks",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldFunctionCode", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldFunctionCode",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldIfElseBlocks", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldIfElseBlocks",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldSections", L, F),
    row!("matlab.editor.codefolding", "InitiallyFoldSections", L, F),
    row!("matlab.editor.codefolding", "FoldSpmdBlocks", L, T),
    row!("matlab.editor.codefolding", "InitiallyFoldSpmdBlocks", L, F),
    row!("matlab.editor.codefolding", "FoldSwitchCaseBlocks", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldSwitchCaseBlocks",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldTryCatchBlocks", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldTryCatchBlocks",
        L,
        F
    ),
    row!("matlab.editor.codefolding", "FoldWhileBlocks", L, T),
    row!(
        "matlab.editor.codefolding",
        "InitiallyFoldWhileBlocks",
        L,
        F
    ),
    row!("matlab.editor.backup", "EnableFileBackup", L, T),
    row!(
        "matlab.editor.backup",
        "Frequency",
        POSITIVE,
        Factory::Number(5.)
    ),
    row!("matlab.editor.backup", "SaveUntitled", L, T),
    row!("matlab.editor.backup", "DeleteOnClose", L, T),
    row!("matlab.editor.backup", "ReplaceExtension", L, T),
    row!(
        "matlab.editor.backup",
        "FileExtensionToReplace",
        Kind::Text,
        Factory::Char("asv")
    ),
    row!(
        "matlab.editor.backup",
        "FileExtensionToAppend",
        Kind::Text,
        Factory::Char("~")
    ),
    row!("matlab.editor.backup", "SaveIntoSourceFolder", L, T),
    row!(
        "matlab.editor.backup",
        "SaveToFolder",
        Kind::Text,
        Factory::None
    ),
    row!("matlab.editor.autoformat", "EnableAutoFormatting", L, T),
    row!("matlab.editor.autoformat", "AsteriskForItalicAndBold", L, T),
    row!(
        "matlab.editor.autoformat",
        "UnderscoreForItalicAndBold",
        L,
        T
    ),
    row!(
        "matlab.editor.autoformat",
        "BacktickAndBarForMonospace",
        L,
        T
    ),
    row!("matlab.editor.autoformat", "SectionBreak", L, T),
    row!("matlab.editor.autoformat", "SectionBreakAndHeading", L, T),
    row!("matlab.editor.autoformat", "DollarSignForLatex", L, T),
    row!("matlab.editor.autoformat", "URLToHyperlink", L, T),
    row!(
        "matlab.editor.autoformat",
        "AngleBracketsForHyperlink",
        L,
        T
    ),
    row!("matlab.editor.autoformat", "LabelURLToHyperlink", L, T),
    row!("matlab.editor.autoformat", "TrademarkCopyrightSymbol", L, T),
    row!("matlab.editor.autoformat", "HashtagForTitle", L, T),
    row!("matlab.editor.autoformat", "HashtagsForHeading", L, T),
    row!("matlab.editor.autocoding", "EnableAutoCoding", L, T),
    row!("matlab.editor.autocoding", "Parentheses", L, T),
    row!("matlab.editor.autocoding", "CurlyBraces", L, T),
    row!("matlab.editor.autocoding", "SquareBrackets", L, T),
    row!("matlab.editor.autocoding", "SingleQuotes", L, T),
    row!("matlab.editor.autocoding", "DoubleQuotes", L, T),
    row!("matlab.editor.autocoding", "Comments", L, T),
    row!("matlab.editor.autocoding", "CharacterVectors", L, T),
    row!("matlab.editor.autocoding", "Strings", L, T),
    row!("matlab.editor.autocoding", "SplitParentheses", L, T),
    row!("matlab.editor.autocoding", "ControlFlows", L, T),
    row!("matlab.editor.autocoding", "Definitions", L, T),
    row!(
        "matlab.editor.export",
        "FigureFormat",
        Kind::Choice(&["png", "jpeg"]),
        Factory::Char("png")
    ),
    row!(
        "matlab.editor.export",
        "FigureResolution",
        RESOLUTION,
        Factory::Number(600.)
    ),
    row!(
        "matlab.editor.export.pagesetup",
        "PaperSize",
        Kind::Choice(PAPER),
        Factory::None
    ),
    row!(
        "matlab.editor.export.pagesetup",
        "Orientation",
        Kind::Choice(ORIENTATION),
        Factory::Char("Portrait")
    ),
    row!(
        "matlab.editor.export.pagesetup",
        "Margins",
        Kind::Margins,
        Factory::Row(&[72., 72., 72., 72.])
    ),
    row!(
        "matlab.editor.export.pagesetup.pdf",
        "PaperSize",
        Kind::Choice(PAPER),
        Factory::None
    ),
    row!(
        "matlab.editor.export.pagesetup.pdf",
        "Orientation",
        Kind::Choice(ORIENTATION),
        Factory::None
    ),
    row!(
        "matlab.editor.export.pagesetup.pdf",
        "Margins",
        Kind::Margins,
        Factory::None
    ),
    row!(
        "matlab.editor.export.pagesetup.latex",
        "PaperSize",
        Kind::Choice(PAPER),
        Factory::None
    ),
    row!(
        "matlab.editor.export.pagesetup.latex",
        "Orientation",
        Kind::Choice(ORIENTATION),
        Factory::None
    ),
    row!(
        "matlab.editor.export.pagesetup.latex",
        "Margins",
        Kind::Margins,
        Factory::Row(&[134., 125., 134., 120.])
    ),
    row!(
        "matlab.editor.export.pagesetup.docx",
        "PaperSize",
        Kind::Choice(PAPER),
        Factory::None
    ),
    row!(
        "matlab.editor.export.pagesetup.docx",
        "Orientation",
        Kind::Choice(ORIENTATION),
        Factory::None
    ),
    row!(
        "matlab.editor.export.pagesetup.docx",
        "Margins",
        Kind::Margins,
        Factory::None
    ),
    row!(
        "matlab.editor.export.pdf",
        "FigureFormat",
        Kind::Choice(&["png", "jpeg", "bmp", "svg", "tiff"]),
        Factory::None
    ),
    row!(
        "matlab.editor.export.pdf",
        "FigureResolution",
        RESOLUTION,
        Factory::None
    ),
    row!(
        "matlab.editor.export.latex",
        "FigureFormat",
        Kind::Choice(&["eps", "png", "jpeg", "pdf"]),
        Factory::None
    ),
    row!(
        "matlab.editor.export.latex",
        "FigureResolution",
        RESOLUTION,
        Factory::None
    ),
    row!("matlab.editor.find", "WrapAround", L, T),
    row!("matlab.editor.find", "MoveCursorOnType", L, T),
    row!("matlab.editor.find", "HighlightAllResults", L, F),
    row!("matlab.editor.find", "HighlightSelectionMatches", L, F),
    row!("matlab.editor.find", "SeedSearchFromSelection", L, T),
    row!("matlab.editor.find", "SeedSearchFromCursor", L, F),
    row!("matlab.editor.find", "PersistHistoryAcrossSessions", L, T),
    row!("matlab.editor.find", "AddSpaceOnTop", L, F),
    row!("matlab.editor.saving", "SaveFilesPeriodicallyOnline", L, T),
    row!(
        "matlab.editor.saving",
        "PeriodicSaveInterval",
        POSITIVE,
        Factory::Number(1.)
    ),
    row!("matlab.editor.saving", "SaveOutput", L, T),
];
