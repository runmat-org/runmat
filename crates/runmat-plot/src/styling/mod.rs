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
