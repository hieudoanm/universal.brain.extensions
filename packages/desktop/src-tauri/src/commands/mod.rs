use serde_json::Value;
use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;

use crate::filesystem::ProjectStore;
use crate::process::WorkerManager;
use crate::system;

#[tauri::command]
pub fn worker_health(state: State<WorkerManager>) -> crate::process::WorkerHealth {
    state.health()
}

#[tauri::command]
pub fn worker_start(app: AppHandle, state: State<WorkerManager>) -> Result<(), String> {
    state.ensure_started(&app)
}

#[tauri::command]
pub fn worker_stop(state: State<WorkerManager>) {
    state.stop();
}

#[tauri::command]
pub fn worker_restart(app: AppHandle, state: State<WorkerManager>) -> Result<(), String> {
    state.restart(&app)
}

/// Generic JSON-RPC passthrough to the Python worker.
#[tauri::command]
pub fn engine_call(
    method: String,
    params: Option<Value>,
    state: State<WorkerManager>,
) -> Result<Value, String> {
    state.call(&method, params.unwrap_or(Value::Null))
}

#[tauri::command]
pub fn system_stats() -> system::SystemStats {
    system::collect()
}

#[tauri::command]
pub fn list_projects(store: State<ProjectStore>) -> Vec<crate::filesystem::projects::Project> {
    store.list()
}

#[tauri::command]
pub fn create_project(
    name: String,
    root_path: String,
    store: State<ProjectStore>,
) -> Result<crate::filesystem::projects::Project, String> {
    store.create(&name, &root_path)
}

#[tauri::command]
pub fn open_project_dialog(app: AppHandle) -> Option<String> {
    app.dialog()
        .file()
        .blocking_pick_folder()
        .map(|p| p.to_string())
}

/// Read a binary file (e.g. engine-produced .npy previews) as raw bytes.
/// Restricted to .npy files to keep the surface small.
#[tauri::command]
pub fn read_binary_file(path: String) -> Result<tauri::ipc::Response, String> {
    let p = std::path::Path::new(&path);
    if p.extension().and_then(|e| e.to_str()) != Some("npy") {
        return Err("only .npy files are readable".into());
    }
    let bytes = std::fs::read(p).map_err(|e| format!("read failed: {e}"))?;
    Ok(tauri::ipc::Response::new(bytes))
}

/// Native file picker filtered to recording formats MNE can read.
#[tauri::command]
pub fn pick_recording_file(app: AppHandle) -> Option<String> {
    app.dialog()
        .file()
        .add_filter(
            "Neuroscience recordings",
            &["fif", "edf", "bdf", "vhdr", "vmrk", "set", "snirf"],
        )
        .blocking_pick_file()
        .map(|p| p.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filesystem::ProjectStore;
    use crate::process::WorkerManager;
    use tauri::test::mock_app;
    use tauri::Manager;

    #[test]
    fn worker_health_and_stop_use_managed_state() {
        let app = mock_app();
        app.manage(WorkerManager::new());
        assert_eq!(worker_health(app.state()).status, "stopped");
        worker_stop(app.state());
        assert_eq!(worker_health(app.state()).status, "stopped");
    }

    #[test]
    fn engine_call_errors_when_worker_not_running() {
        let app = mock_app();
        app.manage(WorkerManager::new());
        let err = engine_call("health".into(), None, app.state()).unwrap_err();
        assert!(err.contains("not running"));
        let err2 =
            engine_call("health".into(), Some(serde_json::json!({})), app.state()).unwrap_err();
        assert!(err2.contains("not running"));
    }

    #[test]
    fn system_stats_returns_metrics() {
        let s = system_stats();
        assert!(s.memory_total_bytes > 0);
        assert!(s.uptime_seconds > 0);
        assert!(s.disk_total_bytes >= s.disk_used_bytes);
    }

    #[test]
    fn project_commands_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("proj");
        std::fs::create_dir_all(&root).unwrap();
        let app = mock_app();
        app.manage(ProjectStore::at_path(dir.path().join("projects.json")));

        assert!(list_projects(app.state::<ProjectStore>()).is_empty());
        let p = create_project(
            "demo".into(),
            root.to_string_lossy().to_string(),
            app.state::<ProjectStore>(),
        )
        .unwrap();
        assert_eq!(p.name, "demo");
        assert_eq!(list_projects(app.state::<ProjectStore>()).len(), 1);
        assert!(create_project(
            "bad".into(),
            "/no/such/dir".into(),
            app.state::<ProjectStore>()
        )
        .is_err());
    }

    #[test]
    fn read_binary_file_validates_extension_and_reads() {
        let dir = tempfile::tempdir().unwrap();
        let txt = dir.path().join("a.txt");
        std::fs::write(&txt, b"nope").unwrap();
        assert!(read_binary_file(txt.to_string_lossy().to_string()).is_err());

        let npy = dir.path().join("a.npy");
        std::fs::write(&npy, b"npy-bytes").unwrap();
        assert!(read_binary_file(npy.to_string_lossy().to_string()).is_ok());

        let missing = dir.path().join("missing.npy");
        assert!(read_binary_file(missing.to_string_lossy().to_string()).is_err());
    }
}
