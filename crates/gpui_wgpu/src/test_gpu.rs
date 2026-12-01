/// Keeps tests that own a GPU device from overlapping, in this crate's unit
/// tests and in integration tests alike. CPU tests still run in parallel, and
/// runtime contexts are unchanged.
///
/// Native drivers are not reliably safe to drive from several test threads at
/// once: independent DX12 devices crash while one is created as another is
/// torn down, and the Vulkan loader shipped with Ubuntu 26.04 unloads driver
/// libraries while it enumerates adapters, which crashes any other thread that
/// is inside a device call.
pub fn guard() -> std::sync::MutexGuard<'static, ()> {
    static GPU_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GPU_TESTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
