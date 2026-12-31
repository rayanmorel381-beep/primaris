use super::atomic::{AtomicBool, AtomicU8, Ordering};
use core::{cell::UnsafeCell, task::Waker};

pub struct WakeSlot {
    access: AtomicU8,
    value: UnsafeCell<Option<Waker>>,
}

unsafe impl Sync for WakeSlot {}

impl WakeSlot {
    pub const fn new() -> Self {
        Self {
            access: AtomicU8::new(0),
            value: UnsafeCell::new(None),
        }
    }

    pub fn register(&self, waker: &Waker) {
        let replacement = waker.clone();
        if self
            .access
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            replacement.wake();
            return;
        }
        let previous = unsafe { (*self.value.get()).replace(replacement) };
        self.finish();
        drop(previous);
    }

    fn finish(&self) {
        if self
            .access
            .compare_exchange(1, 0, Ordering::Release, Ordering::Acquire)
            .is_ok()
        {
            return;
        }
        let pending = unsafe { (*self.value.get()).take() };
        self.access.store(0, Ordering::Release);
        if let Some(pending) = pending {
            pending.wake();
        }
    }

    pub fn wake(&self) {
        if self.access.fetch_or(2, Ordering::AcqRel) != 0 {
            return;
        }
        let pending = unsafe { (*self.value.get()).take() };
        self.access.store(0, Ordering::Release);
        if let Some(pending) = pending {
            pending.wake();
        }
    }

    pub fn clear(&self) {
        if self
            .access
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let previous = unsafe { (*self.value.get()).take() };
        self.finish();
        drop(previous);
    }
}

impl Default for WakeSlot {
    fn default() -> Self {
        Self::new()
    }
}

struct WakeEntry {
    claimed: AtomicBool,
    wake: WakeSlot,
}

pub struct WakeQueue<const N: usize> {
    entries: [WakeEntry; N],
}

pub struct WakeRegistration<'a> {
    entry: &'a WakeEntry,
}

impl<const N: usize> WakeQueue<N> {
    pub const fn new() -> Self {
        Self {
            entries: [const {
                WakeEntry {
                    claimed: AtomicBool::new(false),
                    wake: WakeSlot::new(),
                }
            }; N],
        }
    }

    pub fn listen(&self) -> Option<WakeRegistration<'_>> {
        let entry = self.entries.iter().find(|entry| {
            entry
                .claimed
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        })?;
        Some(WakeRegistration { entry })
    }

    pub fn wake_all(&self) {
        for entry in &self.entries {
            entry.wake.wake();
        }
    }
}

impl<const N: usize> Default for WakeQueue<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl WakeRegistration<'_> {
    pub fn register(&self, waker: &Waker) {
        self.entry.wake.register(waker);
    }
}

impl Drop for WakeRegistration<'_> {
    fn drop(&mut self) {
        self.entry.wake.clear();
        self.entry.claimed.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{atomic::AtomicUsize, Arc, Barrier},
        task::Wake,
    };

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }

    #[test]
    fn registration_racing_completion_never_loses_the_required_wakeup() {
        let queue = WakeQueue::<1>::new();
        let registration = queue.listen().unwrap();
        assert!(queue.listen().is_none());
        let count = Arc::new(Count(AtomicUsize::new(0)));
        let waker = Waker::from(count.clone());
        let completed = AtomicBool::new(false);
        let start = Barrier::new(2);
        let end = Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..2048 {
                    start.wait();
                    completed.store(true, Ordering::Release);
                    queue.wake_all();
                    end.wait();
                }
            });
            for _ in 0..2048 {
                completed.store(false, Ordering::Release);
                count.0.store(0, Ordering::Release);
                start.wait();
                registration.register(&waker);
                let ready = completed.load(Ordering::Acquire);
                end.wait();
                assert!(ready || count.0.load(Ordering::Acquire) != 0);
            }
        });
        drop(registration);
        assert!(queue.listen().is_some());
    }

    #[test]
    fn callbacks_can_register_the_next_wakeup_without_reentering_locked_storage() {
        struct Next {
            slot: Arc<WakeSlot>,
            next: Waker,
        }
        impl Wake for Next {
            fn wake(self: Arc<Self>) {
                self.slot.register(&self.next);
            }
        }
        let slot = Arc::new(WakeSlot::new());
        let count = Arc::new(Count(AtomicUsize::new(0)));
        let next = Waker::from(count.clone());
        slot.register(&Waker::from(Arc::new(Next {
            slot: slot.clone(),
            next,
        })));
        slot.wake();
        assert_eq!(count.0.load(Ordering::Acquire), 0);
        slot.wake();
        assert_eq!(count.0.load(Ordering::Acquire), 1);
        slot.wake();
        assert_eq!(count.0.load(Ordering::Acquire), 1);
    }
}
