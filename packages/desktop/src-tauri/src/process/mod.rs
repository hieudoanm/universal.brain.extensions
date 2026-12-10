pub mod worker;

pub use worker::WorkerManager;

use serde::Serialize;

#[derive(Clone, Serialize)]
pub struct WorkerHealth {
    pub status: String,
    pub python_version: Option<String>,
    pub packages: std::collections::HashMap<String, Option<String>>,
    pub detail: Option<String>,
    /// Torch compute devices reported by the engine's health handshake
    /// (sysinfo can't see GPU/MPS on macOS).
    pub accelerator: Option<serde_json::Value>,
}
