// Copyright 2026 The firecracker-macos authors.
// SPDX-License-Identifier: BSD-3-Clause

//! `eventfd(2)` for macOS: a counter plus a pipe that holds one byte while the counter is not
//! zero, so that the descriptor can be polled.
//!
//! KVM's irqfd and ioeventfd are kernel consumers and producers of an eventfd. Here they are
//! direct calls: [`EventFd::set_hook`] runs a function on each write instead of counting it.

use std::io;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

/// Linux's `EFD_CLOEXEC`. Descriptors are always close-on-exec here.
pub const EFD_CLOEXEC: i32 = 0o2000000;
/// Linux's `EFD_NONBLOCK`.
pub const EFD_NONBLOCK: i32 = 0o4000;
/// Linux's `EFD_SEMAPHORE`: each read takes one off the counter.
pub const EFD_SEMAPHORE: i32 = 1;

type Hook = Arc<dyn Fn() -> io::Result<()> + Send + Sync>;

struct Shared {
    counter: Mutex<u64>,
    write_end: OwnedFd,
    hook: RwLock<Option<Hook>>,
    nonblock: bool,
    semaphore: bool,
}

/// A macOS stand-in for a Linux eventfd.
pub struct EventFd {
    shared: Arc<Shared>,
    read_end: OwnedFd,
}

impl std::fmt::Debug for EventFd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EventFd({})", self.read_end.as_raw_fd())
    }
}

fn cvt(ret: i32) -> io::Result<i32> {
    if ret < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(ret)
    }
}

impl EventFd {
    /// Create a new EventFd with an initial value of zero.
    pub fn new(flag: i32) -> io::Result<EventFd> {
        let mut fds = [0; 2];
        // SAFETY: `fds` has room for the two descriptors, which are owned right away.
        let (read_end, write_end) = unsafe {
            cvt(libc::pipe(fds.as_mut_ptr()))?;
            (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1]))
        };
        for fd in fds {
            // SAFETY: both descriptors are open.
            unsafe {
                cvt(libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC))?;
                cvt(libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK))?;
            }
        }
        Ok(EventFd {
            shared: Arc::new(Shared {
                counter: Mutex::new(0),
                write_end,
                hook: RwLock::new(None),
                nonblock: flag & EFD_NONBLOCK != 0,
                semaphore: flag & EFD_SEMAPHORE != 0,
            }),
            read_end,
        })
    }

    fn counter(&self) -> MutexGuard<'_, u64> {
        self.shared.counter.lock().unwrap()
    }

    /// Add `v` to the counter, or call the hook if there is one.
    pub fn write(&self, v: u64) -> io::Result<()> {
        if v == 0 {
            return Ok(());
        }
        let installed = self.shared.hook.read().unwrap();
        if let Some(hook) = installed.clone() {
            drop(installed);
            return hook();
        }
        // A concurrent set_hook must see this write when it checks for a pending count.
        let mut counter = self.counter();
        drop(installed);
        let new = counter
            .checked_add(v)
            .filter(|&new| new != u64::MAX)
            .ok_or_else(|| io::Error::from_raw_os_error(libc::EAGAIN))?;
        if *counter == 0 {
            // SAFETY: writes one byte from a valid buffer to an open descriptor.
            let ret =
                unsafe { libc::write(self.shared.write_end.as_raw_fd(), [1u8].as_ptr().cast(), 1) };
            if ret != 1 {
                return Err(io::Error::last_os_error());
            }
        }
        *counter = new;
        Ok(())
    }

    /// Consume a nonzero count while keeping the pipe in sync.
    fn consume(&self, counter: &mut u64) -> io::Result<u64> {
        if self.shared.semaphore && *counter > 1 {
            *counter -= 1;
            return Ok(1);
        }
        let mut byte = [0u8];
        // SAFETY: reads one byte into a valid buffer from an open descriptor.
        let ret = unsafe { libc::read(self.read_end.as_raw_fd(), byte.as_mut_ptr().cast(), 1) };
        if ret != 1 {
            return Err(io::Error::last_os_error());
        }
        Ok(std::mem::take(counter))
    }

    /// Return the counter and reset it to zero. If it is zero, fail with `EAGAIN` or wait,
    /// depending on `EFD_NONBLOCK`.
    pub fn read(&self) -> io::Result<u64> {
        loop {
            let mut counter = self.counter();
            if *counter != 0 {
                return self.consume(&mut counter);
            }
            drop(counter);
            if self.shared.nonblock {
                return Err(io::Error::from_raw_os_error(libc::EAGAIN));
            }
            let mut poll = libc::pollfd {
                fd: self.read_end.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: `poll` is one valid pollfd.
            cvt(unsafe { libc::poll(&mut poll, 1, -1) })?;
        }
    }

    /// Clone this EventFd. Both share one counter and one hook.
    pub fn try_clone(&self) -> io::Result<EventFd> {
        Ok(EventFd {
            shared: self.shared.clone(),
            read_end: self.read_end.try_clone()?,
        })
    }

    /// Call `hook` on every write instead of counting it, or go back to counting. A count that
    /// was pending is delivered to the new hook, as KVM does when it attaches an irqfd.
    /// If delivery fails, keep the count and the previous hook. The hook must not call back
    /// into this eventfd during registration.
    pub fn set_hook(&self, hook: Option<Hook>) -> io::Result<()> {
        let mut installed = self.shared.hook.write().unwrap();
        if let Some(deliver) = &hook {
            let mut counter = self.counter();
            if *counter != 0 {
                deliver()?;
                self.consume(&mut counter)?;
            }
        }
        *installed = hook;
        Ok(())
    }
}

impl AsRawFd for EventFd {
    fn as_raw_fd(&self) -> RawFd {
        self.read_end.as_raw_fd()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn counts_clones_and_blocks() {
        let evt = EventFd::new(EFD_NONBLOCK).unwrap();
        assert_eq!(evt.read().unwrap_err().raw_os_error(), Some(libc::EAGAIN));
        let clone = evt.try_clone().unwrap();
        evt.write(2).unwrap();
        clone.write(3).unwrap();
        assert_eq!(clone.read().unwrap(), 5);
        assert_eq!(evt.read().unwrap_err().raw_os_error(), Some(libc::EAGAIN));

        let semaphore = EventFd::new(EFD_NONBLOCK | EFD_SEMAPHORE).unwrap();
        semaphore.write(2).unwrap();
        assert_eq!(semaphore.read().unwrap(), 1);
        assert_eq!(semaphore.read().unwrap(), 1);
        assert!(semaphore.read().is_err());

        let blocking = EventFd::new(0).unwrap();
        let writer = blocking.try_clone().unwrap();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            writer.write(7).unwrap();
        });
        assert_eq!(blocking.read().unwrap(), 7);
        thread.join().unwrap();
    }

    #[test]
    fn hook_gets_writes_and_the_pending_count() {
        let evt = EventFd::new(EFD_NONBLOCK).unwrap();
        evt.write(1).unwrap();
        let calls = Arc::new(AtomicU32::new(0));
        let seen = calls.clone();
        evt.set_hook(Some(Arc::new(move || {
            seen.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })))
        .unwrap();
        evt.try_clone().unwrap().write(1).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        evt.set_hook(None).unwrap();
        assert!(evt.read().is_err());
        evt.write(4).unwrap();
        assert_eq!(evt.read().unwrap(), 4);
    }

    #[test]
    fn hook_reports_delivery_errors_to_the_writer() {
        let evt = EventFd::new(EFD_NONBLOCK).unwrap();
        evt.set_hook(Some(Arc::new(|| {
            Err(io::Error::from_raw_os_error(libc::EIO))
        })))
        .unwrap();
        let writer = evt.try_clone().unwrap();
        assert_eq!(writer.write(1).unwrap_err().raw_os_error(), Some(libc::EIO));
    }

    #[test]
    fn failed_hook_install_keeps_the_pending_count() {
        let evt = EventFd::new(EFD_NONBLOCK).unwrap();
        evt.write(2).unwrap();
        let error = evt
            .set_hook(Some(Arc::new(|| {
                Err(io::Error::from_raw_os_error(libc::EIO))
            })))
            .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EIO));
        evt.write(3).unwrap();
        assert_eq!(evt.read().unwrap(), 5);
    }
}
