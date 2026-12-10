use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, Runtime};

use super::WorkerHealth;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
const EVENT_CHANNEL: &str = "engine-event";

pub struct WorkerManager {
    inner: Arc<Mutex<WorkerInner>>,
    next_id: AtomicU64,
}

struct WorkerInner {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    pending: HashMap<u64, mpsc::Sender<Result<Value, String>>>,
    health: WorkerHealth,
}

impl WorkerManager {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(WorkerInner {
                child: None,
                stdin: None,
                pending: HashMap::new(),
                health: WorkerHealth {
                    status: "stopped".into(),
                    python_version: None,
                    packages: Default::default(),
                    detail: None,
                    accelerator: None,
                },
            })),
            next_id: AtomicU64::new(1),
        }
    }

    pub fn health(&self) -> WorkerHealth {
        self.inner.lock().unwrap().health.clone()
    }

    /// Spawn the Python worker if it isn't already running, then wait for
    /// the `health` handshake.
    pub fn ensure_started<R: Runtime>(&self, app: &AppHandle<R>) -> Result<(), String> {
        {
            let inner = self.inner.lock().unwrap();
            if inner.child.is_some() {
                return Ok(());
            }
        }
        self.start(app)
    }

    pub fn start<R: Runtime>(&self, app: &AppHandle<R>) -> Result<(), String> {
        self.stop_inner();

        let engine_dir = engine_dir(app)?;
        let (program, args, envs) = python_invocation(&engine_dir)?;

        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .envs(envs);
        // Route Python logs to stderr; they are forwarded below.
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("UBX_ENGINE_DIR", &engine_dir);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn python worker: {e}"))?;
        let stdin = child.stdin.take().ok_or("worker stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("worker stdout unavailable")?;
        let stderr = child.stderr.take();

        {
            let mut inner = self.inner.lock().unwrap();
            inner.child = Some(child);
            inner.stdin = Some(stdin);
            inner.health = WorkerHealth {
                status: "starting".into(),
                python_version: None,
                packages: Default::default(),
                detail: Some("Worker process started".into()),
                accelerator: None,
            };
        }

        let app_stdout = app.clone();
        let manager = self.clone_shallow();
        std::thread::spawn(move || reader_loop(stdout, app_stdout, manager));

        if let Some(stderr) = stderr {
            let app_stderr = app.clone();
            std::thread::spawn(move || stderr_loop(stderr, app_stderr));
        }

        // Handshake: ask the worker for health with a generous timeout —
        // first run may need to resolve the uv environment.
        match self.call_blocking("health", json!({}), Duration::from_secs(120)) {
            Ok(result) => {
                let mut inner = self.inner.lock().unwrap();
                inner.health = WorkerHealth {
                    status: "ready".into(),
                    python_version: result
                        .get("python_version")
                        .and_then(Value::as_str)
                        .map(String::from),
                    packages: result
                        .get("packages")
                        .and_then(Value::as_object)
                        .map(|m| {
                            m.iter()
                                .map(|(k, v)| (k.clone(), v.as_str().map(String::from)))
                                .collect()
                        })
                        .unwrap_or_default(),
                    detail: None,
                    accelerator: result.get("accelerator").cloned(),
                };
                Ok(())
            }
            Err(e) => {
                let mut inner = self.inner.lock().unwrap();
                inner.health = WorkerHealth {
                    status: "error".into(),
                    python_version: None,
                    packages: Default::default(),
                    detail: Some(e.clone()),
                    accelerator: None,
                };
                Err(e)
            }
        }
    }

    pub fn stop(&self) {
        self.stop_inner();
        let mut inner = self.inner.lock().unwrap();
        inner.health = WorkerHealth {
            status: "stopped".into(),
            python_version: None,
            packages: Default::default(),
            detail: None,
            accelerator: None,
        };
    }

    pub fn restart<R: Runtime>(&self, app: &AppHandle<R>) -> Result<(), String> {
        self.stop();
        self.start(app)
    }

    fn stop_inner(&self) {
        let mut inner = self.inner.lock().unwrap();
        if let Some(mut child) = inner.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        inner.stdin = None;
        for (_, tx) in inner.pending.drain() {
            let _ = tx.send(Err("worker stopped".into()));
        }
    }

    fn clone_shallow(&self) -> Arc<Mutex<WorkerInner>> {
        Arc::clone(&self.inner)
    }

    /// Send a JSON-RPC-style request and wait for the correlated response.
    pub fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        self.call_blocking(method, params, REQUEST_TIMEOUT)
    }

    fn call_blocking(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel();
        let line = json!({"id": id, "method": method, "params": params}).to_string();

        {
            let mut inner = self.inner.lock().unwrap();
            if inner.child.is_none() {
                return Err("python worker is not running".into());
            }
            inner.pending.insert(id, tx);
            if let Some(stdin) = inner.stdin.as_mut() {
                if let Err(e) = writeln!(stdin, "{line}").and_then(|_| stdin.flush()) {
                    inner.pending.remove(&id);
                    return Err(format!("failed to write to worker: {e}"));
                }
            }
        }

        match rx.recv_timeout(timeout) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.inner.lock().unwrap().pending.remove(&id);
                Err(format!("worker request '{method}' timed out"))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => Err("worker connection closed".into()),
        }
    }
}

fn reader_loop<R: Runtime>(
    stdout: impl std::io::Read,
    app: AppHandle<R>,
    manager: Arc<Mutex<WorkerInner>>,
) {
    let reader = BufReader::new(stdout);
    for line in reader.lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
            continue; // non-JSON noise on stdout is ignored
        };

        if let Some(id) = msg.get("id").and_then(Value::as_u64) {
            let result = if let Some(err) = msg.get("error") {
                Err(err.as_str().unwrap_or("worker error").to_string())
            } else {
                Ok(msg.get("result").cloned().unwrap_or(Value::Null))
            };
            if let Some(tx) = manager.lock().unwrap().pending.remove(&id) {
                let _ = tx.send(result);
            }
        } else if let Some(event) = msg.get("event") {
            let _ = app.emit(EVENT_CHANNEL, event.clone());
        }
    }

    // stdout closed: worker exited.
    let mut inner = manager.lock().unwrap();
    for (_, tx) in inner.pending.drain() {
        let _ = tx.send(Err("worker process exited".into()));
    }
    inner.child = None;
    inner.stdin = None;
    inner.health = WorkerHealth {
        status: "stopped".into(),
        python_version: None,
        packages: Default::default(),
        detail: Some("Worker process exited".into()),
        accelerator: None,
    };
    let _ = app.emit("engine-event", json!({"type": "worker.exited", "data": {}}));
}

fn stderr_loop<R: Runtime>(stderr: impl std::io::Read, app: AppHandle<R>) {
    let reader = BufReader::new(stderr);
    for line in reader.lines().map_while(Result::ok) {
        let _ = app.emit(
            "engine-event",
            json!({"type": "worker.log", "data": {"line": line}}),
        );
    }
}

/// Locate the Python engine package.
fn engine_dir<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    if let Ok(dir) = std::env::var("UBX_ENGINE_DIR") {
        return Ok(PathBuf::from(dir));
    }
    // Development: packages/engine relative to this crate.
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../engine")
        .canonicalize()
        .map_err(|e| format!("engine dir not found: {e}"))?;
    if dev.join("pyproject.toml").exists() {
        return Ok(dev);
    }
    // Packaged: engine shipped as a resource.
    let res = app
        .path()
        .resource_dir()
        .map_err(|e| e.to_string())?
        .join("engine");
    if res.join("pyproject.toml").exists() {
        return Ok(res);
    }
    Err("could not locate python engine".into())
}

type PythonInvocation = (String, Vec<String>, Vec<(String, String)>);

/// Decide how to launch Python: prefer `uv run` inside the engine project,
/// fall back to a bare interpreter with PYTHONPATH.
fn python_invocation(engine_dir: &Path) -> Result<PythonInvocation, String> {
    let module = "universal_brain_engine.worker";
    let pyproject = engine_dir.join("pyproject.toml");
    let src = engine_dir.join("src");

    if pyproject.exists() && which("uv").is_some() {
        return Ok((
            "uv".into(),
            vec![
                "run".into(),
                "--project".into(),
                engine_dir.to_string_lossy().to_string(),
                "python".into(),
                "-m".into(),
                module.into(),
            ],
            vec![],
        ));
    }

    let python = which("python3")
        .or_else(|| which("python"))
        .ok_or("no python interpreter found (install uv or python3)".to_string())?;
    // engine path-depends on ../contract — both src dirs go on PYTHONPATH.
    let contract_src = engine_dir
        .parent()
        .map(|p| p.join("contract/src"))
        .unwrap_or_else(|| PathBuf::from("contract/src"));
    let pythonpath = [src.as_path(), contract_src.as_path()]
        .iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join(":");
    Ok((
        python,
        vec!["-m".into(), module.into()],
        vec![("PYTHONPATH".into(), pythonpath)],
    ))
}

fn which(bin: &str) -> Option<String> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().to_string());
        }
    }
    None
}

/// Shared fixtures for tests that mutate process env (PATH, UBX_ENGINE_DIR).
/// Hold the returned guard for the whole test so env changes never overlap.
#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, MutexGuard};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    pub struct FakeEngine {
        _tmp: tempfile::TempDir,
        pub engine_dir: PathBuf,
        pub bin_dir: PathBuf,
    }

    /// A temp engine dir (pyproject.toml) plus a fake `uv` executable that
    /// ignores its args and runs a minimal JSONL worker written in python3.
    pub fn fake_engine() -> FakeEngine {
        let tmp = tempfile::tempdir().unwrap();
        let engine_dir = tmp.path().join("engine");
        let bin_dir = tmp.path().join("bin");
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::write(
            engine_dir.join("pyproject.toml"),
            "[project]\nname = \"fake\"\n",
        )
        .unwrap();

        let worker_py = r#"import json, sys
sys.stderr.write("fake worker stderr line\n")
sys.stderr.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except Exception:
        continue
    mid = msg.get("id")
    if mid is None:
        continue
    method = msg.get("method", "")
    if method == "health":
        result = {
            "python_version": "3.13.0-test",
            "packages": {"numpy": "2.0.0", "broken": None},
            "accelerator": {"cuda": True, "mps": False},
        }
    else:
        result = {"echo": method}
    sys.stdout.write(json.dumps({"id": mid, "result": result}) + "\n")
    sys.stdout.flush()
    sys.stdout.write(json.dumps({"event": {"type": "worker.ready", "data": {}}}) + "\n")
    sys.stdout.flush()
"#;
        let worker_path = bin_dir.join("worker.py");
        std::fs::write(&worker_path, worker_py).unwrap();
        let uv_path = bin_dir.join("uv");
        std::fs::write(
            &uv_path,
            format!("#!/bin/sh\nexec python3 {}\n", worker_path.display()),
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&uv_path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        FakeEngine {
            _tmp: tmp,
            engine_dir,
            bin_dir,
        }
    }

    pub struct EnvGuard {
        _lock: MutexGuard<'static, ()>,
        old_path: Option<std::ffi::OsString>,
        old_engine: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        /// Points UBX_ENGINE_DIR at the fake engine and prepends its bin dir
        /// to PATH so `which("uv")` resolves to the fake executable.
        pub fn apply(fake: &FakeEngine) -> Self {
            let lock = ENV_LOCK.lock().unwrap();
            let old_path = std::env::var_os("PATH");
            let old_engine = std::env::var_os("UBX_ENGINE_DIR");
            let mut paths = vec![fake.bin_dir.clone()];
            if let Some(old) = &old_path {
                paths.extend(std::env::split_paths(old));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                std::env::set_var("PATH", joined);
            }
            std::env::set_var("UBX_ENGINE_DIR", &fake.engine_dir);
            Self {
                _lock: lock,
                old_path,
                old_engine,
            }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.old_path {
                Some(v) => std::env::set_var("PATH", v),
                None => std::env::remove_var("PATH"),
            }
            match &self.old_engine {
                Some(v) => std::env::set_var("UBX_ENGINE_DIR", v),
                None => std::env::remove_var("UBX_ENGINE_DIR"),
            }
        }
    }

    /// Engine dir without env manipulation; only safe under ENV_LOCK.
    pub fn engine_dir_only() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine")
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{engine_dir_only, fake_engine, EnvGuard};
    use super::*;
    use std::io::Cursor;
    use tauri::test::mock_app;

    fn stopped_health() -> WorkerHealth {
        WorkerHealth {
            status: "stopped".into(),
            python_version: None,
            packages: Default::default(),
            detail: None,
            accelerator: None,
        }
    }

    #[test]
    fn health_starts_stopped() {
        assert_eq!(WorkerManager::new().health().status, "stopped");
    }

    #[test]
    fn call_fails_when_worker_not_running() {
        let m = WorkerManager::new();
        assert_eq!(
            m.call("health", json!({})).unwrap_err(),
            "python worker is not running"
        );
    }

    #[test]
    fn stop_is_idempotent() {
        let m = WorkerManager::new();
        m.stop();
        m.stop();
        assert_eq!(m.health().status, "stopped");
    }

    #[test]
    fn which_returns_none_for_unknown_binary() {
        assert!(which("ubx-definitely-not-a-real-binary-xyz").is_none());
    }

    #[test]
    fn python_invocation_without_pyproject_uses_interpreter() {
        let dir = tempfile::tempdir().unwrap();
        let (program, args, envs) = python_invocation(dir.path()).unwrap();
        assert!(program.contains("python"), "unexpected program: {program}");
        assert_eq!(
            args,
            vec![
                "-m".to_string(),
                "universal_brain_engine.worker".to_string()
            ]
        );
        let py_path = dir.path().join("src").to_string_lossy().to_string();
        let contract_path = dir
            .path()
            .parent()
            .unwrap()
            .join("contract/src")
            .to_string_lossy()
            .to_string();
        assert!(envs.contains(&(
            "PYTHONPATH".to_string(),
            format!("{py_path}:{contract_path}")
        )));
    }

    #[test]
    fn engine_dir_prefers_env_var() {
        let fake = fake_engine();
        let _env = EnvGuard::apply(&fake);
        let app = mock_app();
        assert_eq!(engine_dir(app.handle()).unwrap(), fake.engine_dir);
    }

    #[test]
    fn engine_dir_falls_back_to_dev_checkout() {
        let fake = fake_engine();
        let _env = EnvGuard::apply(&fake);
        // Remove the env override; dev checkout path must resolve.
        std::env::remove_var("UBX_ENGINE_DIR");
        let app = mock_app();
        let dir = engine_dir(app.handle()).unwrap();
        assert!(dir.ends_with("engine"), "unexpected dir: {dir:?}");
        assert!(dir.join("pyproject.toml").exists());
    }

    #[test]
    fn python_invocation_prefers_uv_when_available() {
        let fake = fake_engine();
        let _env = EnvGuard::apply(&fake);
        let (program, args, envs) = python_invocation(&fake.engine_dir).unwrap();
        assert_eq!(program, "uv");
        assert!(args.windows(2).any(|w| w == ["run", "--project"]));
        assert!(args.contains(&"universal_brain_engine.worker".to_string()));
        assert!(envs.is_empty());
    }

    #[test]
    fn reader_loop_routes_results_events_and_eof() {
        let app = mock_app();
        let inner = Arc::new(Mutex::new(WorkerInner {
            child: None,
            stdin: None,
            pending: HashMap::new(),
            health: stopped_health(),
        }));
        let (tx7, rx7) = mpsc::channel();
        let (tx8, rx8) = mpsc::channel();
        let (tx9, rx9) = mpsc::channel();
        {
            let mut g = inner.lock().unwrap();
            g.pending.insert(7, tx7);
            g.pending.insert(8, tx8);
            g.pending.insert(9, tx9);
        }
        let input = Cursor::new(
            b"{\"id\":7,\"result\":{\"ok\":true}}\n\
              not json at all\n\
              \n\
              {\"event\":{\"type\":\"worker.ready\",\"data\":{}}}\n\
              {\"id\":8,\"error\":\"boom\"}\n"
                .to_vec(),
        );
        reader_loop(input, app.handle().clone(), Arc::clone(&inner));

        assert_eq!(rx7.recv().unwrap().unwrap()["ok"], json!(true));
        assert_eq!(rx8.recv().unwrap(), Err("boom".to_string()));
        // id 9 never got a response → drained at EOF.
        assert_eq!(
            rx9.recv().unwrap(),
            Err("worker process exited".to_string())
        );
        let g = inner.lock().unwrap();
        assert_eq!(g.health.status, "stopped");
        assert_eq!(g.health.detail.as_deref(), Some("Worker process exited"));
        assert!(g.child.is_none() && g.stdin.is_none());
    }

    #[test]
    fn stderr_loop_consumes_lines() {
        let app = mock_app();
        let input = Cursor::new(b"stderr one\nstderr two\n".to_vec());
        stderr_loop(input, app.handle().clone());
    }

    #[cfg(unix)]
    #[test]
    fn spawned_worker_full_lifecycle() {
        let fake = fake_engine();
        let _env = EnvGuard::apply(&fake);
        let app = mock_app();
        let manager = WorkerManager::new();

        manager.ensure_started(app.handle()).unwrap();
        let h = manager.health();
        assert_eq!(h.status, "ready");
        assert_eq!(h.python_version.as_deref(), Some("3.13.0-test"));
        assert_eq!(
            h.packages.get("numpy").and_then(|v| v.as_deref()),
            Some("2.0.0")
        );
        assert_eq!(h.packages.get("broken").and_then(|v| v.as_deref()), None);
        assert_eq!(h.accelerator, Some(json!({"cuda": true, "mps": false})));

        // Second ensure is a no-op while the child lives.
        manager.ensure_started(app.handle()).unwrap();

        let res = manager
            .call("datasets.list_recordings", json!({"project_root": "/x"}))
            .unwrap();
        assert_eq!(res["echo"], "datasets.list_recordings");

        manager.restart(app.handle()).unwrap();
        assert_eq!(manager.health().status, "ready");

        manager.stop();
        assert_eq!(manager.health().status, "stopped");
        assert!(manager.call("health", json!({})).is_err());
    }

    #[test]
    fn dev_engine_dir_helper_points_at_engine() {
        let dir = engine_dir_only().canonicalize().unwrap();
        assert!(dir.join("pyproject.toml").exists());
    }
}
