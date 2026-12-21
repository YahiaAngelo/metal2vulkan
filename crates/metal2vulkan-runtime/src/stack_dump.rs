//! vphone-linux: every thread's stack on standard error, once per process, where the runtime
//! finds itself waiting past a bound it should never pass (a device recovery that does not end).
//! A deadlock in a QEMU of reims-vgpu left no backtrace: the host's ptrace scope keeps a
//! debugger off the process, so the process says it itself.
//!
//! Each thread of the process gets a real-time signal whose handler writes the thread's id and
//! name, then its return addresses (glibc's `backtrace` and `backtrace_symbols_fd`, which write
//! straight to the descriptor) to standard error; the threads are signalled one by one, 50 ms
//! apart, so their stacks do not interleave. An address in an executable without exported
//! symbols reads `(+0xOFFSET)`: `addr2line -f -C -e <executable> 0xOFFSET` names it. Linux only;
//! elsewhere nothing.

#[cfg(target_os = "linux")]
mod imp {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    extern "C" {
        fn backtrace(buffer: *mut *mut libc::c_void, size: libc::c_int) -> libc::c_int;
        fn backtrace_symbols_fd(buffer: *const *mut libc::c_void, size: libc::c_int, fd: libc::c_int);
    }

    /// Whether the process dumped its stacks already.
    static DUMPED: AtomicBool = AtomicBool::new(false);

    /// The signal: one QEMU does not use (it takes `SIGUSR1` for its vCPU kicks).
    fn signal() -> libc::c_int {
        libc::SIGRTMIN() + 7
    }

    /// Write `bytes` to standard error, as a signal handler may.
    fn put(bytes: &[u8]) {
        // SAFETY: a write of the slice's bytes to descriptor 2.
        unsafe { libc::write(2, bytes.as_ptr().cast(), bytes.len()) };
    }

    /// Write `n` in decimal, as a signal handler may.
    fn put_number(mut n: u64) {
        let mut digits = [0u8; 20];
        let mut at = digits.len();
        loop {
            at -= 1;
            digits[at] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        put(&digits[at..]);
    }

    /// The handler: this thread's id, name and stack.
    extern "C" fn handler(_: libc::c_int) {
        let mut frames = [std::ptr::null_mut::<libc::c_void>(); 96];
        // SAFETY: a buffer of 96 frames; `backtrace` was called once before any signal, so its
        // library is loaded and it allocates nothing here.
        let n = unsafe { backtrace(frames.as_mut_ptr(), 96) };
        let mut name = [0u8; 17];
        // SAFETY: PR_GET_NAME writes at most 16 bytes and a NUL into the buffer.
        unsafe { libc::prctl(libc::PR_GET_NAME, name.as_mut_ptr()) };
        let len = name.iter().position(|&b| b == 0).unwrap_or(16);
        put(b"metal2vulkan: stack of thread ");
        // SAFETY: gettid has no preconditions.
        put_number(unsafe { libc::gettid() } as u64);
        put(b" \"");
        put(&name[..len]);
        put(b"\":\n");
        // SAFETY: `n` frames `backtrace` filled.
        unsafe { backtrace_symbols_fd(frames.as_ptr(), n, 2) };
    }

    /// Every thread's stack on standard error, once per process, `why` said first.
    pub(crate) fn dump(why: &str) {
        if DUMPED.swap(true, Ordering::SeqCst) {
            return;
        }
        eprintln!(
            "metal2vulkan: {why}: every thread's stack follows (addr2line -f -C -e <executable> \
             <offset> names an address of an executable without exported symbols)"
        );
        // Its library loaded, and what it allocates allocated, before any handler runs.
        let mut frames = [std::ptr::null_mut::<libc::c_void>(); 4];
        // SAFETY: a buffer of 4 frames.
        unsafe { backtrace(frames.as_mut_ptr(), 4) };
        // SAFETY: a plain handler for a signal nothing else in the process takes.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handler as extern "C" fn(libc::c_int) as usize;
            action.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(signal(), &action, std::ptr::null_mut());
        }
        if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
            for line in maps.lines().filter(|line| line.contains("r-xp")) {
                eprintln!("metal2vulkan: map {line}");
            }
        }
        // SAFETY: getpid has no preconditions.
        let pid = unsafe { libc::getpid() };
        let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
            return;
        };
        let tids: Vec<libc::pid_t> = tasks
            .filter_map(|task| task.ok()?.file_name().to_str()?.parse().ok())
            .collect();
        for tid in tids {
            // SAFETY: a signal to a thread of this process, which the handler above takes.
            unsafe { libc::syscall(libc::SYS_tgkill, pid, tid, signal()) };
            std::thread::sleep(Duration::from_millis(50));
        }
        eprintln!("metal2vulkan: end of the stacks");
    }
}

/// Every thread's stack on standard error, once per process (the module docs).
#[cfg(target_os = "linux")]
pub(crate) fn dump(why: &str) {
    imp::dump(why);
}

/// Nothing off Linux.
#[cfg(not(target_os = "linux"))]
pub(crate) fn dump(_why: &str) {}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    /// The dump signals each thread, which writes its stack, and the process goes on: in a
    /// child, whose standard error the test reads
    #[test]
    fn every_thread_writes_its_stack() {
        const CHILD: &str = "M2V_STACK_DUMP_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let (tx, rx) = std::sync::mpsc::channel::<()>();
            let parked = std::thread::Builder::new()
                .name("parked-one".to_owned())
                .spawn(move || rx.recv().ok())
                .unwrap();
            super::dump("a test");
            drop(tx);
            parked.join().unwrap();
            println!("went on");
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "stack_dump::tests::every_thread_writes_its_stack",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{out:?}");
        assert!(String::from_utf8_lossy(&out.stdout).contains("went on"));
        assert!(stderr.contains("stack of thread") && stderr.contains("\"parked-one\""), "{stderr}");
        assert!(stderr.contains("end of the stacks"), "{stderr}");
    }
}
