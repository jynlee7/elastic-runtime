//! Apps the user marks as games from the menu, and the file that keeps them across restarts.
//!
//! The runtime owns the file, as the controller owns pause. The control thread is its only
//! writer, and a restart reads it once. See `docs/design/stage5-menubar.md`, section 5.

use std::{
    collections::BTreeMap,
    ffi::CString,
    fmt, fs,
    io::{self, Write},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

/// The longest bundle id. Apple's own limit is wider than any real id.
const MAX_ID: usize = 255;

/// A bundle id: 1 to 255 characters from letters, digits, `.`, `-` and `_`. Parsed where text
/// enters the runtime (a socket request or the games file), so nothing downstream checks again.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct BundleId(String);

impl TryFrom<String> for BundleId {
    type Error = String;

    fn try_from(text: String) -> Result<Self, String> {
        let ok = (1..=MAX_ID).contains(&text.len())
            && text
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'));
        if ok {
            Ok(Self(text))
        } else {
            Err(format!("{text:?} is not a bundle id"))
        }
    }
}

impl BundleId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BundleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A menu request to mark or unmark one app.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Treat {
    pub bundle_id: BundleId,
    pub treat: bool,
}

/// The apps the user marked, by bundle id, each with the name to show while it is not running.
pub type Marked = BTreeMap<BundleId, String>;

#[derive(Serialize, Deserialize)]
struct Entry {
    bundle_id: BundleId,
    name: String,
}

#[derive(Serialize, Deserialize)]
struct Contents {
    games: Vec<Entry>,
}

/// `~/Library/Application Support/elastic/games.json`. It is per user and survives reboots, and
/// the temp dir that holds the socket does not.
pub fn default_path() -> io::Result<PathBuf> {
    let home = std::env::home_dir()
        .filter(|home| !home.as_os_str().is_empty())
        .ok_or_else(|| io::Error::other("no home directory"))?;
    Ok(home.join("Library/Application Support/elastic/games.json"))
}

/// Reads the marked apps. A missing file is an empty set. A file that is not valid is
/// `InvalidData`, so the caller decides what to do with it.
pub fn load(path: &Path) -> io::Result<Marked> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Marked::new()),
        Err(e) => return Err(e),
    };
    let contents: Contents =
        serde_json::from_str(&text).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(contents
        .games
        .into_iter()
        .map(|entry| (entry.bundle_id, entry.name))
        .collect())
}

/// Moves a file that [`load`] rejected to the first free name of `<path>.bad`, `<path>.bad.1`,
/// and so on, so the next save does not destroy it. The move is one `renamex_np` with
/// `RENAME_EXCL`: it never replaces a name that is taken, so an earlier set-aside file survives,
/// and a save that lands after it makes a new `path` the move does not touch.
pub fn set_aside(path: &Path) -> io::Result<PathBuf> {
    let from = CString::new(path.as_os_str().as_bytes())?;
    for n in 0u32.. {
        let mut bad = path.as_os_str().to_owned();
        bad.push(".bad");
        if n > 0 {
            bad.push(format!(".{n}"));
        }
        let bad = PathBuf::from(bad);
        let to = CString::new(bad.as_os_str().as_bytes())?;
        // SAFETY: both arguments are NUL-terminated strings that outlive the call.
        if unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), libc::RENAME_EXCL) } == 0 {
            return Ok(bad);
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::AlreadyExists {
            return Err(e);
        }
    }
    Err(io::Error::other("no free name to set the file aside"))
}

/// Writes the set to a temp file in the same directory, syncs it, and renames it over `path`, so
/// a crash leaves the old file or the new one.
pub fn save(path: &Path, marked: &Marked) -> io::Result<()> {
    let contents = Contents {
        games: marked
            .iter()
            .map(|(bundle_id, name)| Entry {
                bundle_id: bundle_id.clone(),
                name: name.clone(),
            })
            .collect(),
    };
    let mut text = serde_json::to_string_pretty(&contents).map_err(io::Error::other)?;
    text.push('\n');
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut temp = path.as_os_str().to_owned();
    temp.push(format!(".{}.tmp", std::process::id()));
    let temp = PathBuf::from(temp);
    let write = || -> io::Result<()> {
        let mut file = fs::File::create(&temp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        fs::rename(&temp, path)
    };
    write().inspect_err(|_| {
        let _ = fs::remove_file(&temp);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(text: &str) -> BundleId {
        BundleId::try_from(text.to_owned()).unwrap()
    }

    fn dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("eg{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn bundle_ids_are_validated_where_they_enter() {
        for ok in [
            "com.apple.TextEdit",
            "com.riotgames.RiotGames.RiotClient",
            "a_b-c",
        ] {
            assert!(BundleId::try_from(ok.to_owned()).is_ok(), "{ok}");
        }
        for bad in ["", "a b", "a/b", "a\n", "é", &"a".repeat(256)] {
            assert!(BundleId::try_from(bad.to_owned()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_treat_request_must_be_exactly_a_bundle_id_and_a_bool() {
        let parse = |text| serde_json::from_str::<Treat>(text).is_ok();
        assert!(parse(r#"{"bundle_id":"com.apple.TextEdit","treat":true}"#));
        for bad in [
            r#"{"bundle_id":"com.apple.TextEdit"}"#,
            r#"{"treat":true}"#,
            r#"{"bundle_id":"","treat":true}"#,
            r#"{"bundle_id":"com.a","treat":"yes"}"#,
            r#"{"bundle_id":"com.a","treat":true,"extra":1}"#,
        ] {
            assert!(!parse(bad), "{bad}");
        }
    }

    #[test]
    fn a_saved_set_loads_back_and_leaves_no_temp_file() {
        let dir = dir("roundtrip");
        let path = dir.join("nested/games.json");
        assert!(load(&path).unwrap().is_empty(), "missing is empty");
        let marked = Marked::from([
            (id("com.apple.TextEdit"), "TextEdit".to_owned()),
            (id("com.valvesoftware.steam"), "Steam".to_owned()),
        ]);
        save(&path, &marked).unwrap();
        assert_eq!(load(&path).unwrap(), marked);
        save(&path, &Marked::new()).unwrap();
        assert!(load(&path).unwrap().is_empty());
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_corrupt_file_is_invalid_data_and_can_be_set_aside() {
        let dir = dir("corrupt");
        let path = dir.join("games.json");
        for bad in [
            "not json",
            "{}",
            r#"{"games":[{"bundle_id":"bad id","name":"x"}]}"#,
            "",
        ] {
            fs::write(&path, bad).unwrap();
            assert_eq!(load(&path).unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
        let bad = set_aside(&path).unwrap();
        assert_eq!(fs::read_to_string(&bad).unwrap(), "");
        assert!(load(&path).unwrap().is_empty());

        fs::write(&path, "second").unwrap();
        let second = set_aside(&path).unwrap();
        assert_ne!(second, bad);
        assert_eq!(fs::read_to_string(&bad).unwrap(), "");
        assert_eq!(fs::read_to_string(&second).unwrap(), "second");
        assert!(load(&path).unwrap().is_empty());
        fs::remove_dir_all(dir).unwrap();
    }
}
