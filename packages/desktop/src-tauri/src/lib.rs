mod commands;
mod filesystem;
mod process;
mod system;

use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(process::WorkerManager::new())
        .manage(filesystem::ProjectStore::new())
        .invoke_handler(tauri::generate_handler![
            commands::worker_health,
            commands::worker_start,
            commands::worker_stop,
            commands::worker_restart,
            commands::engine_call,
            commands::system_stats,
            commands::list_projects,
            commands::create_project,
            commands::open_project_dialog,
            commands::read_binary_file,
            commands::pick_recording_file,
        ])
        .setup(|app| {
            // Spawn the Python worker once the event loop is ready so it can
            // emit events back to the webview.
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let manager = handle.state::<process::WorkerManager>();
                if let Err(e) = manager.ensure_started(&handle) {
                    eprintln!("failed to start python worker: {e}");
                }
            });
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
