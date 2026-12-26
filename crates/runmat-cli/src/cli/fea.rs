use clap::Args;

/// Selects one runnable root of a `.fea` document for `check`, `plan` and `run`.
#[derive(Args, Clone, Debug, Default)]
pub struct FeaRootArgs {
    /// Select a study declared by the root .fea module
    #[arg(long, conflicts_with = "sweep")]
    pub study: Option<String>,
    /// Select a sweep declared by the root .fea module
    #[arg(long, conflicts_with = "study")]
    pub sweep: Option<String>,
}

impl FeaRootArgs {
    pub fn is_empty(&self) -> bool {
        self.study.is_none() && self.sweep.is_none()
    }
}

/// How `snapshot` and `render-snapshot` draw their posters and scenes. Context geometry is drawn
/// in every view's scene, so the live viewer shows it too.
#[derive(Args, Clone, Debug)]
pub struct SnapshotPresentationArgs {
    /// Draw this CAD file around the result as translucent context geometry (repeatable).
    /// Append `@OPACITY` (0 to 1, default 0.12) to set its surface opacity. Context geometry
    /// is drawn as shape only and carries no result; each view records its files.
    #[arg(long = "context", value_name = "FILE[@OPACITY]")]
    pub context: Vec<String>,
    /// Length unit of the context files' coordinates
    #[arg(long, default_value = "m", value_name = "m|mm|in")]
    pub context_units: String,
    /// Caption drawn as each view's title, stating what was solved
    #[arg(long)]
    pub caption: Option<String>,
    /// Poster size in pixels
    #[arg(long, default_value = "1200x750", value_name = "WIDTHxHEIGHT")]
    pub poster_size: String,
    /// Poster camera direction as MATLAB `view(az, el)` in degrees (default: the standard
    /// poster view, about view(19, 23))
    #[arg(long, value_name = "AZ,EL", allow_hyphen_values = true)]
    pub view_angle: Option<String>,
    /// What the poster camera frames: `all` (the result and its context geometry) or `result`
    /// (the solved mesh alone, with context geometry reaching past the frame)
    #[arg(long, default_value = "all", value_name = "all|result")]
    pub frame: String,
    /// Frame this multiple of the framed bounds (1 or more), centered on them, so a `result`
    /// frame keeps some of the surrounding context in view
    #[arg(long, default_value_t = 1.0, value_name = "FACTOR")]
    pub frame_padding: f32,
    /// Frame the framed bounds to this share of the poster width (0.05 to 0.84), beside the
    /// legend when there is room, instead of filling the poster less its 8% margin. With
    /// `--frame result` the solved bodies are the framing target.
    #[arg(long, value_name = "SHARE")]
    pub frame_width: Option<f32>,
    /// Draw only the context parts that lie wholly inside the poster frame, so the context
    /// shows what surrounds the result and nothing is cut at the poster's edges. Needs
    /// `--frame result`. The saved scenes hold the same cropped context.
    #[arg(long)]
    pub crop_context: bool,
    /// Leave the floor grid out of posters and scenes
    #[arg(long)]
    pub no_grid: bool,
    /// Leave the corner orientation triad out of posters and scenes
    #[arg(long)]
    pub no_triad: bool,
    /// Draw poster text (caption, legend, triad) this many times its standard size; a poster
    /// shown small, such as a website hero on a phone, uses about 2
    #[arg(long, default_value_t = 1.0, value_name = "FACTOR")]
    pub text_scale: f32,
    /// Poster theme: the app's dark or light plot theme for the background, grid, text, legend
    /// and triad. `both` writes the dark poster `<view>.png` and the light one beside it,
    /// `<view>.light.png`; `dark` or `light` writes that one as `<view>.png`. Scenes are the
    /// same in both; only the posters differ.
    #[arg(long, default_value = "both", value_name = "both|dark|light")]
    pub theme: String,
    /// Cut section views normal to this axis at this fraction of the result's extent along it
    /// (0 at its minimum, 1 at its maximum; default 0.5). Default: through the center, across
    /// the result's thinnest axis
    #[arg(long, value_name = "x|y|z[@FRACTION]")]
    pub section: Option<String>,
    /// Largest scene file a view may write, in bytes (default 16 MiB, the app's scene file
    /// limit). A larger view is drawn lighter until it fits: corner triangles for a quadratic
    /// surface, a coarser section cap. Each view records what that leaves out.
    #[arg(long, default_value_t = 16 * 1024 * 1024, value_name = "BYTES")]
    pub max_scene_bytes: usize,
}

/// Reads a duration such as `45min`, `2h`, `1h30min`, `90s` or `1d`. A number needs its unit.
pub(crate) fn parse_time_limit(text: &str) -> Result<std::time::Duration, String> {
    let expected = || {
        format!("`{text}` is not a duration; write a number and a unit: d, h, min or s, such as 2h or 1h30min")
    };
    let mut rest = text.trim();
    let mut total = 0_u64;
    while !rest.is_empty() {
        let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        let count = rest[..digits].parse::<u64>().map_err(|_| expected())?;
        rest = rest[digits..].trim_start();
        let letters = rest.len()
            - rest
                .trim_start_matches(|c: char| c.is_ascii_alphabetic())
                .len();
        let unit = match &rest[..letters] {
            "d" => 86_400,
            "h" => 3_600,
            "min" | "m" => 60,
            "s" => 1,
            _ => return Err(expected()),
        };
        rest = rest[letters..].trim_start();
        total = count
            .checked_mul(unit)
            .and_then(|seconds| total.checked_add(seconds))
            .ok_or_else(expected)?;
    }
    if total == 0 {
        return Err("the time limit must be longer than zero; leave it out for no limit".into());
    }
    Ok(std::time::Duration::from_secs(total))
}

#[cfg(test)]
mod time_limit_tests {
    use super::parse_time_limit;

    #[test]
    fn a_time_limit_is_a_number_with_a_unit() {
        for (text, seconds) in [
            ("90s", 90),
            ("45min", 2_700),
            ("45m", 2_700),
            ("2h", 7_200),
            ("1h30min", 5_400),
            ("1d 2h", 93_600),
        ] {
            assert_eq!(parse_time_limit(text).unwrap().as_secs(), seconds, "{text}");
        }
        for text in [
            "",
            "0h",
            "2",
            "h",
            "2 hours",
            "-1h",
            "1.5h",
            "99999999999999999999h",
        ] {
            assert!(parse_time_limit(text).is_err(), "{text}");
        }
    }
}
