//! Tests of the watch on threads that are named like CubeCL's device threads.
//!
//! `tests/serving_backends.rs` provokes a real loss on the accelerators.

use std::sync::{Mutex, MutexGuard, PoisonError};

use burn::backend::Flex;

use super::*;

/// Backend without a device thread.
type TestBackend = Flex<f32, i32>;

/// Held by every test that loses something, because the count is shared by all threads.
static SERIAL: Mutex<()> = Mutex::new(());

/// Lets no other test lose anything until the guard is dropped.
pub(in crate::serving) fn exclusively() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Panics on a thread with this name.
pub(in crate::serving) fn panic_on(thread: &str, message: &'static str) {
    let panicked = thread::Builder::new()
        .name(thread.into())
        .spawn(move || panic!("{message}"))
        .unwrap()
        .join();
    assert!(panicked.is_err());
}

/// Returns a watch that counts losses although Flex has none.
fn watch() -> DeviceWatch<TestBackend> {
    DeviceWatch::start(&Default::default()).with_hook()
}

/// CubeCL's names are recognized, and those of other threads are not.
#[test]
fn device_threads_have_known_names() {
    for name in ["DSD-0-0", "DSU-0-0", "DSD-1-12"] {
        assert!(is_device_thread(name), "{name}");
    }
    for name in [
        "",
        "main",
        "engine",
        "DS",
        "DSX-0-0",
        "tokio-runtime-worker",
    ] {
        assert!(!is_device_thread(name), "{name}");
    }
}

/// Every loss is reported once to every watch, with the reason of the first one.
#[test]
fn losses_are_reported_once() {
    let _guard = exclusively();
    let (mut first, mut second) = (watch(), watch());
    first.check("start").unwrap();
    panic_on("DSD-7-0", "no memory for 12 bytes\nNo backtrace available");
    panic_on("DSD-7-0", "no such buffer");
    let error = first.check("load the model").unwrap_err();
    assert!(matches!(error, Error::BackendCapability(_)), "{error:?}");
    assert!(
        error
            .to_string()
            .ends_with("the device failed to load the model: no memory for 12 bytes"),
        "{error}"
    );
    first.check("go on").unwrap();
    // The reason has been told, but not that something was lost.
    let error = second.finish("load another model").unwrap_err();
    assert!(error.to_string().contains("standard error"), "{error}");
    second.finish("go on").unwrap();
    // A watch that starts later is not concerned.
    watch().finish("start").unwrap();
    panic_on("DSU-7-0", "");
    let error = first.finish("compute").unwrap_err();
    assert!(
        error.to_string().ends_with("failed to compute: "),
        "{error}"
    );
}

/// Panics of other threads are no losses of a device.
#[test]
fn other_panics_are_ignored() {
    let _guard = exclusively();
    let mut watch = watch();
    panic_on("engine", "something else");
    watch.finish("compute").unwrap();
}

/// Without a device thread there is nothing to count, and no hook is needed.
#[test]
fn flex_is_not_counted() {
    let watch = DeviceWatch::<TestBackend>::start(&Default::default());
    assert_eq!(watch.known, None);
}

/// Every backend that is not known to lack a device thread is counted.
#[cfg(feature = "autodiff")]
#[test]
fn other_backends_are_counted() {
    let _guard = exclusively();
    let device = Default::default();
    let watch = DeviceWatch::<burn::backend::Autodiff<TestBackend>>::start(&device);
    assert!(watch.known.is_some());
}
