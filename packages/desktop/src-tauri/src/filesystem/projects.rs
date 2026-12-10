use std::path::PathBuf;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub root_path: String,
    pub created_at: String,
    pub modified_at: String,
    pub description: Option<String>,
}

/// Stores project metadata as a single JSON file in the app data dir.
/// Project payloads (recordings, results) live inside each project's own
/// directory; this index only holds pointers.
pub struct ProjectStore {
    path: PathBuf,
    inner: Mutex<Vec<Project>>,
}

impl ProjectStore {
    pub fn new() -> Self {
        let dir =
            directories::ProjectDirs::from("studio", "UniversalBrain", "UniversalBrain Studio")
                .map(|d| d.data_dir().to_path_buf())
                .unwrap_or_else(std::env::temp_dir);
        let _ = std::fs::create_dir_all(&dir);
        Self::from_path(dir.join("projects.json"))
    }

    fn from_path(path: PathBuf) -> Self {
        let projects = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        Self {
            path,
            inner: Mutex::new(projects),
        }
    }

    #[cfg(test)]
    pub(crate) fn at_path(path: PathBuf) -> Self {
        Self::from_path(path)
    }

    fn persist(&self, projects: &[Project]) {
        if let Ok(json) = serde_json::to_string_pretty(projects) {
            let _ = std::fs::write(&self.path, json);
        }
    }

    pub fn list(&self) -> Vec<Project> {
        self.inner.lock().unwrap().clone()
    }

    pub fn create(&self, name: &str, root_path: &str) -> Result<Project, String> {
        let root = PathBuf::from(root_path);
        if !root.is_dir() {
            return Err(format!("not a directory: {root_path}"));
        }
        let mut projects = self.inner.lock().unwrap();
        let now = chrono_now();
        let project = Project {
            id: uuid::Uuid::new_v4().to_string(),
            name: name.to_string(),
            root_path: root_path.to_string(),
            created_at: now.clone(),
            modified_at: now,
            description: None,
        };
        // Create the project skeleton inside the chosen folder.
        for sub in ["datasets", "recordings", "models", "experiments", "results"] {
            let _ = std::fs::create_dir_all(root.join(sub));
        }
        let _ = std::fs::write(
            root.join("project.json"),
            serde_json::to_string_pretty(&project).unwrap_or_default(),
        );
        projects.push(project.clone());
        projects.sort_by(|a, b| b.modified_at.cmp(&a.modified_at));
        self.persist(&projects);
        Ok(project)
    }
}

fn chrono_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_unix(secs)
}

/// RFC 3339 UTC timestamp without pulling in chrono.
fn format_unix(secs: u64) -> String {
    let days = secs / 86400;
    // Civil-from-days algorithm (Howard Hinnant).
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    let secs_of_day = secs % 86400;
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        secs_of_day / 3600,
        (secs_of_day % 3600) / 60,
        secs_of_day % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store_in(dir: &std::path::Path) -> ProjectStore {
        ProjectStore::at_path(dir.join("projects.json"))
    }

    #[test]
    fn format_unix_renders_rfc3339() {
        assert_eq!(format_unix(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix(1_704_067_200), "2024-01-01T00:00:00Z");
        assert_eq!(format_unix(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(format_unix(1_700_000_000), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn list_is_empty_for_fresh_store() {
        let dir = tempfile::tempdir().unwrap();
        assert!(store_in(dir.path()).list().is_empty());
    }

    #[test]
    fn create_makes_skeleton_and_persists() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("proj");
        std::fs::create_dir_all(&root).unwrap();
        let store = store_in(dir.path());

        let p = store.create("demo", root.to_str().unwrap()).unwrap();
        assert_eq!(p.name, "demo");
        assert_eq!(p.root_path, root.to_str().unwrap());
        assert!(p.created_at.ends_with('Z') && p.created_at.contains('T'));
        for sub in ["datasets", "recordings", "models", "experiments", "results"] {
            assert!(root.join(sub).is_dir(), "missing {sub}");
        }
        assert!(root.join("project.json").is_file());
        assert_eq!(store.list().len(), 1);

        // A new store over the same file sees the project.
        let reloaded = store_in(dir.path());
        assert_eq!(reloaded.list()[0].id, p.id);
    }

    #[test]
    fn create_rejects_non_directory() {
        let dir = tempfile::tempdir().unwrap();
        let store = store_in(dir.path());
        assert!(store.create("bad", "/definitely/not/a/dir").is_err());
        assert!(store.list().is_empty());
    }
}
