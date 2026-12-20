//! Portable metadata from resources/mpackage.json. Reading a definition
//! does not install its folders or grant access to dependencies.
use semver::{Version, VersionReq};
use serde::Deserialize;
use std::collections::HashSet;
use uuid::Uuid;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Definition {
    pub name: String,
    pub version: Version,
    #[serde(deserialize_with = "uuid")]
    pub id: Uuid,
    pub schema_version: Version,
    #[serde(default)]
    pub folders: Vec<Folder>,
    #[serde(default, deserialize_with = "dependencies")]
    pub dependencies: Vec<Dependency>,
}

#[derive(Debug, Deserialize)]
pub struct Folder {
    pub path: String,
    #[serde(default = "matlab")]
    pub languages: Vec<Language>,
}
#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Matlab,
    Java,
}
fn matlab() -> Vec<Language> {
    vec![Language::Matlab]
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Dependency {
    pub name: String,
    #[serde(deserialize_with = "uuid")]
    pub id: Uuid,
    #[serde(default)]
    pub compatible_versions: String,
}

fn uuid<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Uuid, D::Error> {
    let raw = String::deserialize(de)?;
    Uuid::parse_str(&raw).map_err(serde::de::Error::custom)
}

fn dependencies<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Vec<Dependency>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum List {
        Items(Vec<Dependency>),
        Empty(String),
    }
    match List::deserialize(de)? {
        List::Items(v) => Ok(v),
        List::Empty(s) if s.is_empty() => Ok(Vec::new()),
        List::Empty(_) => Err(serde::de::Error::custom("expected a dependency list")),
    }
}

impl Dependency {
    pub fn accepts(&self, candidate: &Definition) -> Result<bool, String> {
        if candidate.id != self.id || candidate.name != self.name {
            return Ok(false);
        }
        let range = self.compatible_versions.trim();
        if range.is_empty() {
            return Ok(true);
        }
        if let Ok(exact) = Version::parse(range) {
            return Ok(exact == candidate.version);
        }
        // The manifest uses whitespace for conjunction, semver uses commas.
        let normalized = range
            .split_ascii_whitespace()
            .map(|s| s.trim_end_matches(','))
            .collect::<Vec<_>>()
            .join(",");
        let req = VersionReq::parse(&normalized)
            .map_err(|e| format!("invalid version range for {}: {e}", self.name))?;
        Ok(req.matches(&candidate.version))
    }
}

fn identifier(s: &str) -> bool {
    s.starts_with(|c: char| c.is_alphabetic()) && s.chars().all(|c| c.is_alphanumeric() || c == '_')
}

impl Definition {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let mut def: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if !identifier(&def.name) {
            return Err("invalid package name".into());
        }
        if def.schema_version.major != 1 {
            return Err(format!("unsupported schemaVersion {}", def.schema_version));
        }
        for folder in &mut def.folders {
            folder.path = folder.path.replace('\\', "/");
            if folder.path.contains([':', '\0'])
                || folder.path.split('/').any(|s| matches!(s, "" | "." | ".."))
            {
                return Err("expected a relative package folder".into());
            }
        }
        let mut names = HashSet::new();
        let mut ids = HashSet::new();
        for dep in &def.dependencies {
            if !identifier(&dep.name)
                || dep.id == def.id
                || !names.insert(&dep.name)
                || !ids.insert(dep.id)
            {
                return Err("invalid, duplicate or recursive package dependency".into());
            }
        }
        Ok(def)
    }
}
