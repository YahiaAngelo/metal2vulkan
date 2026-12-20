//! vphone-linux: a simulated loss of the `VkDevice`, so a consumer's handling of a device
//! recovery can be exercised in a full run (a VM boot) without a real GPU fault.
//!
//! `M2V_SIMULATE_DEVICE_LOSS=N` marks the device of the `N`th command buffer the process commits
//! lost, just after that commit hands its batches on; `N+` does so at every `N`th commit. The
//! runtime then runs exactly the path a driver's `VK_ERROR_DEVICE_LOST` takes (`line.rs`): the
//! next call that needs the device recovers it on a new `VkDevice`, the command buffers in
//! flight fail as the hang (`GpuHang`) and its victims (`GpuRecoveryVictim`), the objects of the
//! kinds `carry.rs` lists go on, and `Degradation::DeviceRecovered` is announced. As with
//! [`Device::recover_for_test`], the lost `VkDevice` itself keeps working, so work submitted to
//! it before the mark completes. Unset, empty, `0` or unparsable: nothing is simulated, and a
//! commit pays one relaxed load. A device the consumer made (`Device::from_raw`), which the
//! runtime cannot make again, is never marked. Each simulated loss writes one line to standard
//! error.

use super::Device;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// The variable read once per process.
const VARIABLE: &str = "M2V_SIMULATE_DEVICE_LOSS";

/// The commit count at which to mark the device lost, and whether every multiple of it does.
fn plan() -> Option<(u64, bool)> {
    static PLAN: OnceLock<Option<(u64, bool)>> = OnceLock::new();
    *PLAN.get_or_init(|| parse(&std::env::var(VARIABLE).ok()?))
}

/// `N` or `N+`, `N` at least 1.
fn parse(value: &str) -> Option<(u64, bool)> {
    let value = value.trim();
    let (count, every) = match value.strip_suffix('+') {
        Some(count) => (count, true),
        None => (value, false),
    };
    count
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|&n| n > 0)
        .map(|n| (n, every))
}

/// The process's commits so far.
static COMMITS: AtomicU64 = AtomicU64::new(0);

/// After a command buffer of `device` was committed: mark `device` lost where the plan says so.
pub(crate) fn after_commit(device: &Device) {
    let Some((n, every)) = plan() else {
        return;
    };
    let count = COMMITS.fetch_add(1, Ordering::Relaxed) + 1;
    if !(count == n || (every && count % n == 0)) {
        return;
    }
    if !device.line().recovers() {
        eprintln!(
            "metal2vulkan: {VARIABLE}: commit {count}: the device cannot be made again (made by \
             the consumer); no loss simulated"
        );
        return;
    }
    eprintln!("metal2vulkan: {VARIABLE}: commit {count}: marking the VkDevice lost");
    device.mark_lost();
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn the_variable_names_a_count_and_whether_it_repeats() {
        assert_eq!(parse("5"), Some((5, false)));
        assert_eq!(parse(" 12+ "), Some((12, true)));
        assert_eq!(parse("0"), None);
        assert_eq!(parse("0+"), None);
        assert_eq!(parse(""), None);
        assert_eq!(parse("x"), None);
        assert_eq!(parse("-3"), None);
    }
}
