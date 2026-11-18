//! Modern styling and theming system for RunMat plots
//!
//! Provides professional themes, typography, and layout systems that integrate
//! seamlessly with RunMat's configuration system.

pub mod config;
pub mod theme;

pub use config::{validate_theme_config, FigureThemeMode, PlotThemeConfig, ThemeVariant};
pub use theme::{Layout, ModernDarkTheme, Typography};
