use serde::Serialize;
use sysinfo::System;

#[derive(Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: String,
    pub memory_total_bytes: Option<u64>,
    pub memory_used_bytes: Option<u64>,
    pub utilization_percent: Option<f64>,
}

#[derive(Serialize)]
pub struct SystemStats {
    pub cpu_percent: f64,
    pub memory_used_bytes: u64,
    pub memory_total_bytes: u64,
    pub gpu: Vec<GpuInfo>,
    pub disk_used_bytes: u64,
    pub disk_total_bytes: u64,
    pub uptime_seconds: u64,
}

/// Sample real OS metrics. GPU telemetry is not exposed by sysinfo on macOS;
/// fields stay null rather than fabricated.
pub fn collect() -> SystemStats {
    let Ok(mut sys) = System::new() else {
        return SystemStats {
            cpu_percent: 0.0,
            memory_used_bytes: 0,
            memory_total_bytes: 0,
            gpu: vec![],
            disk_used_bytes: 0,
            disk_total_bytes: 0,
            uptime_seconds: System::uptime().unwrap_or(0),
        };
    };
    sys.refresh_cpu_all();
    sys.refresh_memory();

    let (disk_used, disk_total) = sysinfo::Disks::new_with_refreshed_list()
        .map(|disks| {
            disks
                .iter()
                .find(|d| d.mount_point() == std::path::Path::new("/"))
                .or_else(|| disks.iter().next())
                .map(|d| {
                    let total = d.total_space();
                    (total.saturating_sub(d.available_space()), total)
                })
                .unwrap_or((0, 0))
        })
        .unwrap_or((0, 0));

    SystemStats {
        cpu_percent: sys.global_cpu_usage() as f64,
        memory_used_bytes: sys.used_memory(),
        memory_total_bytes: sys.total_memory(),
        // sysinfo does not expose GPU telemetry; the Python engine reports
        // CUDA devices separately when available.
        gpu: vec![],
        disk_used_bytes: disk_used,
        disk_total_bytes: disk_total,
        uptime_seconds: System::uptime().unwrap_or(0),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn collect_returns_sane_metrics() {
        let s = super::collect();
        assert!(s.memory_total_bytes > 0);
        assert!(s.disk_total_bytes >= s.disk_used_bytes);
        assert!(s.uptime_seconds > 0);
        assert!(s.cpu_percent >= 0.0);
        assert!(s.gpu.is_empty());
    }
}
