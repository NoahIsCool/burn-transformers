//! Notices work that a GPU backend loses without an error.
//!
//! Burn's GPU backends are built on CubeCL, which gives every device a thread
//! of its own. A kernel that the device rejects is reported by the next read.
//! A buffer that does not fit in memory is not: in CubeCL 0.10, the version of
//! Burn 0.21, the device thread panics, catches the panic, and goes on. Every
//! kernel that needs the missing buffer is lost in the same way, and a later
//! read succeeds and returns whatever its own buffer held before. A model that
//! was served from a decode state of twice the GPU's memory answered every
//! request, and every answer was wrong.
//!
//! The panic is the only trace, so a [`DeviceWatch`] counts the panics of
//! device threads with a panic hook. A device thread runs its tasks in the
//! order of their submission, and a read is one of them. When a read returns,
//! everything that its values depend on has therefore run or is counted.
//!
//! From CubeCL 0.11 (Burn 0.22) on, a buffer carries its error to every read
//! that depends on it, and this module can be removed
//! (`docs/upstream/22-cubecl-lost-allocations.md`).

use core::marker::PhantomData;
use std::{
    panic,
    sync::{Mutex, MutexGuard, Once, PoisonError},
    thread,
};

use burn::tensor::backend::Backend;

use crate::{Error, Result, operations};

/// What the device threads of this process have lost.
struct Losses {
    /// Number of tasks since the hook was installed.
    count: u64,
    /// Why the first task since the last report was lost; the later ones mostly
    /// follow from it.
    reason: Option<String>,
}

/// Written by the panic hook.
static LOSSES: Mutex<Losses> = Mutex::new(Losses {
    count: 0,
    reason: None,
});

/// Locks [`LOSSES`], whose content is valid even after a panic.
fn losses() -> MutexGuard<'static, Losses> {
    LOSSES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Returns whether CubeCL gives this name to a thread that runs a device.
///
/// The names are `DS`, `U` (graphs of a fusion backend) or `D` (kernels), and
/// the type and the index of the device, such as `DSD-0-0`.
fn is_device_thread(name: &str) -> bool {
    name.starts_with("DSD-") || name.starts_with("DSU-")
}

/// Counts panics of device threads from now on; installs the hook only once.
fn install_hook() {
    /// Lets only the first call of the process install the hook.
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |panic| {
            if thread::current().name().is_some_and(is_device_thread) {
                let message = panic.payload_as_str().unwrap_or("a panic without a text");
                let mut losses = losses();
                losses.count += 1;
                // Further lines are a backtrace.
                losses
                    .reason
                    .get_or_insert_with(|| message.lines().next().unwrap_or_default().into());
            }
            previous(panic);
        }));
    });
}

/// Notices work that a GPU backend loses without an error.
///
/// With Burn 0.21, a buffer that does not fit in the memory of a GPU is no
/// error: the backend prints a panic of its device thread, goes on, and
/// returns wrong numbers. A watch turns that into an error:
///
/// ```
/// # use burn::backend::Flex as Gpu;
/// use transformers::serving::DeviceWatch;
///
/// let device = Default::default();
/// let mut watch = DeviceWatch::<Gpu>::start(&device);
/// // Load a model, for example.
/// watch.finish("load the model")?;
/// # Ok::<_, transformers::Error>(())
/// ```
///
/// An [`Engine`](super::Engine) has a watch of its own. The first watch of a
/// process on a GPU backend installs a panic hook, which does its counting and
/// then calls the hook that was there before. A program that sets another hook
/// later must call the previous one from it, or losses go unnoticed. Losses
/// are counted for all devices of the process together. The Flex backend
/// computes on the caller's threads and loses nothing, so a watch on it does
/// not install the hook.
#[derive(Debug)]
pub struct DeviceWatch<B: Backend> {
    /// The device.
    device: B::Device,
    /// Losses that were reported or are older than the watch; `None` if the
    /// backend loses nothing.
    known: Option<u64>,
    /// The backend, of which the watch holds no value.
    backend: PhantomData<fn() -> B>,
}

impl<B: Backend> DeviceWatch<B> {
    /// Watches from now on.
    pub fn start(device: &B::Device) -> Self {
        let watch = Self {
            device: device.clone(),
            known: None,
            backend: PhantomData,
        };
        if operations::is_inference_flex::<B>(device) {
            watch
        } else {
            watch.with_hook()
        }
    }

    /// Counts the losses of device threads, whatever the backend.
    pub(super) fn with_hook(self) -> Self {
        install_hook();
        Self {
            known: Some(losses().count),
            ..self
        }
    }

    /// Returns an error if work was lost since the last call, or since the start.
    ///
    /// Right after a value was read from the device, this covers everything
    /// that the value depends on. The error says that the device failed to do
    /// `work`, such as "load the model".
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] with the reason of the first loss.
    pub fn check(&mut self, work: &str) -> Result<()> {
        let Some(known) = &mut self.known else {
            return Ok(());
        };
        let mut losses = losses();
        if losses.count == *known {
            return Ok(());
        }
        *known = losses.count;
        // Another watch may have reported the reason already.
        let reason = losses
            .reason
            .take()
            .unwrap_or_else(|| "standard error has the reason".into());
        Err(failure(work, reason))
    }

    /// Waits until the device has done all its work, and returns an error if any of it failed.
    ///
    /// This covers the failures that the backend reports itself as well as
    /// those of [`check`](Self::check).
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] with the reason.
    pub fn finish(&mut self, work: &str) -> Result<()> {
        let reported = B::sync(&self.device);
        // Called in any case, so that the next call does not report this loss.
        let lost = self.check(work);
        reported.map_err(|error| failure(work, error))?;
        lost
    }
}

/// Returns the error of a device that failed to do `work`.
fn failure(work: &str, reason: impl core::fmt::Display) -> Error {
    Error::BackendCapability(format!("the device failed to {work}: {reason}"))
}

#[cfg(test)]
#[path = "device_tests.rs"]
pub(super) mod tests;
