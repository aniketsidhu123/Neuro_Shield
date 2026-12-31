//! Process memory telemetry (Windows: GetProcessMemoryInfo).

#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct MemInfo {
    pub rss_mb: f64,
    pub peak_rss_mb: f64,
}

#[cfg(windows)]
pub fn mem_info() -> Option<MemInfo> {
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0 {
            Some(MemInfo {
                rss_mb: c.WorkingSetSize as f64 / (1024.0 * 1024.0),
                peak_rss_mb: c.PeakWorkingSetSize as f64 / (1024.0 * 1024.0),
            })
        } else {
            None
        }
    }
}

#[cfg(not(windows))]
pub fn mem_info() -> Option<MemInfo> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let get = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
            .map(|kb| kb / 1024.0)
    };
    Some(MemInfo {
        rss_mb: get("VmRSS:")?,
        peak_rss_mb: get("VmHWM:")?,
    })
}
