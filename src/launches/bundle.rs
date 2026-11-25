//! Reading an app bundle's `Info.plist`. Pure file parsing, no AppKit.

use std::{
    io,
    path::{Path, PathBuf},
};

use serde::Serialize;

/// The raw `LSApplicationCategoryType`, e.g. `public.app-category.board-games`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct AppCategory(String);

impl AppCategory {
    pub fn new(raw: impl Into<String>) -> Self {
        Self(raw.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// `public.app-category.games` and every `public.app-category.*-games` subcategory.
    pub fn is_game(&self) -> bool {
        self.0
            .strip_prefix("public.app-category.")
            .is_some_and(|rest| rest == "games" || rest.ends_with("-games"))
    }
}

/// What we read from `Contents/Info.plist`.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct BundleInfo {
    pub bundle_id: Option<String>,
    pub name: Option<String>,
    pub category: Option<AppCategory>,
    /// The main executable, `Contents/MacOS/<CFBundleExecutable>`. Without that key, the bundle's
    /// name minus `.app`, which is what `CFBundle` falls back to.
    pub executable: PathBuf,
    /// `LSBackgroundOnly` or `LSUIElement`: a daemon or agent, not an app the user launched.
    pub background_only: bool,
}

impl BundleInfo {
    /// Parse the `Info.plist` of the `.app` bundle at `bundle`.
    pub fn read(bundle: &Path) -> io::Result<Self> {
        let plist = plist::Value::from_file(bundle.join("Contents/Info.plist"))
            .map_err(io::Error::other)?;
        let dict = plist
            .as_dictionary()
            .ok_or_else(|| io::Error::other("Info.plist is not a dictionary"))?;
        let string = |key: &str| dict.get(key)?.as_string().map(str::to_owned);
        let flag = |key: &str| {
            dict.get(key).is_some_and(|v| {
                v.as_boolean().unwrap_or(false)
                    || v.as_string().is_some_and(|s| s == "1")
                    || v.as_signed_integer() == Some(1)
            })
        };
        let macos = bundle.join("Contents/MacOS");
        let executable = match string("CFBundleExecutable") {
            Some(name) => macos.join(name),
            None => macos.join(bundle.file_stem().unwrap_or_default()),
        };
        Ok(Self {
            bundle_id: string("CFBundleIdentifier"),
            name: string("CFBundleDisplayName").or_else(|| string("CFBundleName")),
            category: string("LSApplicationCategoryType").map(AppCategory::new),
            executable,
            background_only: flag("LSBackgroundOnly") || flag("LSUIElement"),
        })
    }
}

/// The outermost `.app` directory containing `executable`, if any.
///
/// Outermost, because helper apps nest inside the main bundle
/// (`Game.app/Contents/Frameworks/Helper.app/...`) and the main one is what has the category.
pub fn enclosing_app(executable: &Path) -> Option<PathBuf> {
    executable
        .ancestors()
        .filter(|p| p.extension().is_some_and(|e| e == "app"))
        .last()
        .map(Path::to_path_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_categories() {
        for raw in [
            "public.app-category.games",
            "public.app-category.board-games",
            "public.app-category.action-games",
            "public.app-category.role-playing-games",
        ] {
            assert!(AppCategory::new(raw).is_game(), "{raw}");
        }
        for raw in [
            "public.app-category.utilities",
            "public.app-category.developer-tools",
            "com.example.board-games",
            "public.app-category.gamestuff",
            "",
        ] {
            assert!(!AppCategory::new(raw).is_game(), "{raw}");
        }
    }

    #[test]
    fn enclosing_app_is_outermost() {
        let exe = Path::new("/Apps/Game.app/Contents/Frameworks/H.app/Contents/MacOS/H");
        assert_eq!(enclosing_app(exe), Some("/Apps/Game.app".into()));
        assert_eq!(enclosing_app(Path::new("/usr/bin/true")), None);
    }

    #[test]
    fn chess_is_a_games_subcategory() {
        let info = BundleInfo::read(Path::new("/System/Applications/Chess.app")).unwrap();
        assert_eq!(info.bundle_id.as_deref(), Some("com.apple.Chess"));
        let category = info.category.expect("Chess declares a category");
        assert_eq!(category.as_str(), "public.app-category.board-games");
        assert!(category.is_game());
    }

    #[test]
    fn executable_without_cf_bundle_executable_is_the_bundle_name() {
        let bundle = std::env::temp_dir().join(format!("{}/Game.app", std::process::id()));
        std::fs::create_dir_all(bundle.join("Contents")).unwrap();
        plist::Value::Dictionary(plist::Dictionary::new())
            .to_file_xml(bundle.join("Contents/Info.plist"))
            .unwrap();
        let info = BundleInfo::read(&bundle);
        std::fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
        assert_eq!(info.unwrap().executable, bundle.join("Contents/MacOS/Game"));
    }

    #[test]
    fn calculator_is_not_a_game() {
        let info = BundleInfo::read(Path::new("/System/Applications/Calculator.app")).unwrap();
        assert!(!info.category.is_some_and(|c| c.is_game()));
    }
}
