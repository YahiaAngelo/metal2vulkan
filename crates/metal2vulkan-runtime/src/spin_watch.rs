//! vphone-linux: a diagnostic for the runtime's waits that spin on an atomic (`yield_now`) with no
//! bound: one that spins past [`AFTER`] says so on standard error, once, naming the wait and the
//! thread. A QEMU whose main thread spun at 99% of a CPU at shutdown after a device recovery,
//! deaf to SIGTERM, gave no backtrace; this names such a wait the next time.

use std::time::{Duration, Instant};

/// How long a wait spins before it says so.
const AFTER: Duration = Duration::from_secs(5);

/// One spinning wait's watch, made as the wait begins.
pub(crate) struct SpinWatch {
    what: &'static str,
    began: Option<Instant>,
    said: bool,
    turns: u32,
}

impl SpinWatch {
    /// The watch of the wait `what` names.
    pub(crate) const fn new(what: &'static str) -> SpinWatch {
        SpinWatch {
            what,
            began: None,
            said: false,
            turns: 0,
        }
    }

    /// One more turn of the wait: past [`AFTER`], said once. The clock is read every 1024 turns.
    pub(crate) fn turn(&mut self) {
        self.turns = self.turns.wrapping_add(1);
        if self.said || self.turns % 1024 != 0 {
            return;
        }
        let began = *self.began.get_or_insert_with(Instant::now);
        if began.elapsed() >= AFTER {
            self.said = true;
            let thread = std::thread::current();
            eprintln!(
                "metal2vulkan: thread {} has spun {} s in {}, and spins on",
                thread.name().unwrap_or("(unnamed)"),
                AFTER.as_secs(),
                self.what
            );
        }
    }
}
