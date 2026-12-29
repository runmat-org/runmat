//! The native host palette is shared by windows, Runtime queries and exports.

use super::{PlotThemeConfig, ThemeVariant};
use std::sync::RwLock;

#[derive(Default)]
struct NativeHostTheme {
    selected: RwLock<Option<PlotThemeConfig>>,
}

static HOST_THEME: NativeHostTheme = NativeHostTheme {
    selected: RwLock::new(None),
};

impl NativeHostTheme {
    fn current(&self, startup_override: Option<&str>) -> PlotThemeConfig {
        if let Some(theme) = self
            .selected
            .read()
            .ok()
            .and_then(|selected| selected.as_ref().cloned())
        {
            return theme;
        }
        let variant = match startup_override.map(str::trim) {
            Some("classic_light" | "light") => ThemeVariant::ClassicLight,
            Some("high_contrast") => ThemeVariant::HighContrast,
            _ => ThemeVariant::ModernDark,
        };
        PlotThemeConfig {
            variant,
            ..PlotThemeConfig::default()
        }
    }

    fn publish(&self, config: PlotThemeConfig) -> Result<(), String> {
        config.validate()?;
        *self
            .selected
            .write()
            .map_err(|_| "plot theme config lock poisoned".to_owned())? = Some(config);
        Ok(())
    }
}

pub(super) fn export_config() -> PlotThemeConfig {
    let startup = std::env::var("RUNMAT_PLOT_THEME").ok();
    HOST_THEME.current(Some(
        startup
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("light"),
    ))
}

/// Return the application theme, or the native startup default before an
/// application publishes one.
pub fn current_native_plot_theme_config() -> PlotThemeConfig {
    HOST_THEME.current(std::env::var("RUNMAT_PLOT_THEME").ok().as_deref())
}

/// Install the appearance selected by this native application. The caller
/// retains ownership of scheduling the repaint of its existing surfaces.
pub fn publish_native_plot_theme_config(config: PlotThemeConfig) -> Result<(), String> {
    HOST_THEME.publish(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::styling::FigureThemeMode;

    #[test]
    fn native_host_theme_drives_auto_palette_and_preserves_manual_overrides() {
        let host = NativeHostTheme::default();
        assert_eq!(
            host.current(Some("light")).variant,
            ThemeVariant::ClassicLight
        );
        assert_eq!(
            host.current(Some("high_contrast")).variant,
            ThemeVariant::HighContrast
        );

        for variant in [ThemeVariant::ClassicLight, ThemeVariant::ModernDark] {
            host.publish(PlotThemeConfig {
                variant,
                ..PlotThemeConfig::default()
            })
            .unwrap();
            let config = host.current(Some("high_contrast"));
            assert_eq!(config.variant, variant);
            assert_eq!(config.for_figure(FigureThemeMode::Auto).variant, variant);
            assert_eq!(
                config.for_figure(FigureThemeMode::Light).variant,
                ThemeVariant::ClassicLight
            );
            assert_eq!(
                config.for_figure(FigureThemeMode::Dark).variant,
                ThemeVariant::ModernDark
            );
        }

        assert!(host
            .publish(PlotThemeConfig {
                variant: ThemeVariant::Custom,
                custom_colors: None,
                ..PlotThemeConfig::default()
            })
            .is_err());
        assert_eq!(host.current(None).variant, ThemeVariant::ModernDark);
    }
}
