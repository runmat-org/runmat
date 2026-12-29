//! Modern styling and theming system for RunMat plots
//!
//! Provides professional themes, typography, and layout systems that integrate
//! seamlessly with RunMat's configuration system.

pub mod config;
#[cfg(not(target_arch = "wasm32"))]
mod native_host;
pub mod theme;

pub use config::{validate_theme_config, FigureThemeMode, PlotThemeConfig, ThemeVariant};
#[cfg(not(target_arch = "wasm32"))]
pub use native_host::{current_native_plot_theme_config, publish_native_plot_theme_config};
pub use theme::{Layout, ModernDarkTheme, Typography};

/// Saved images default to a light palette. Explicit host and figure choices take precedence.
pub fn export_theme_config() -> PlotThemeConfig {
    #[cfg(not(target_arch = "wasm32"))]
    {
        native_host::export_config()
    }
    #[cfg(target_arch = "wasm32")]
    {
        PlotThemeConfig::default().for_figure(FigureThemeMode::Light)
    }
}
