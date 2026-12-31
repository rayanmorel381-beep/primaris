use core::cell::UnsafeCell;
use core::hint::spin_loop;

pub use core::sync::atomic::{
    compiler_fence, fence, AtomicBool, AtomicU16, AtomicU32, AtomicU8, AtomicUsize, Ordering,
};

static CELL_LOCK: AtomicBool = AtomicBool::new(false);

struct CellGuard;

impl CellGuard {
    fn acquire() -> Self {
        while CELL_LOCK
            .compare_exchange_weak(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            while CELL_LOCK.load(Ordering::Relaxed) {
                spin_loop();
            }
        }
        Self
    }
}

impl Drop for CellGuard {
    fn drop(&mut self) {
        CELL_LOCK.store(false, Ordering::SeqCst);
    }
}

pub struct AtomicCell<T: Copy> {
    value: UnsafeCell<T>,
}

unsafe impl<T: Copy + Send> Sync for AtomicCell<T> {}

fn load_order(order: Ordering) {
    assert!(
        matches!(
            order,
            Ordering::Relaxed | Ordering::Acquire | Ordering::SeqCst
        ),
        "invalid load ordering"
    );
}

fn store_order(order: Ordering) {
    assert!(
        matches!(
            order,
            Ordering::Relaxed | Ordering::Release | Ordering::SeqCst
        ),
        "invalid store ordering"
    );
}

impl<T: Copy> AtomicCell<T> {
    pub const fn new(value: T) -> Self {
        Self {
            value: UnsafeCell::new(value),
        }
    }

    pub const fn is_lock_free() -> bool {
        false
    }

    pub fn load(&self, order: Ordering) -> T {
        load_order(order);
        let _guard = CellGuard::acquire();
        unsafe { *self.value.get() }
    }

    pub fn store(&self, value: T, order: Ordering) {
        store_order(order);
        let _guard = CellGuard::acquire();
        unsafe {
            *self.value.get() = value;
        }
    }

    pub fn swap(&self, value: T, _order: Ordering) -> T {
        let _guard = CellGuard::acquire();
        unsafe { core::mem::replace(&mut *self.value.get(), value) }
    }

    pub fn get_mut(&mut self) -> &mut T {
        self.value.get_mut()
    }

    pub fn into_inner(self) -> T {
        self.value.into_inner()
    }
}

impl<T: Copy + Default> Default for AtomicCell<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

pub type AtomicU64 = AtomicCell<u64>;

impl AtomicCell<u64> {
    pub fn compare_exchange(
        &self,
        current: u64,
        new: u64,
        _success: Ordering,
        failure: Ordering,
    ) -> Result<u64, u64> {
        load_order(failure);
        let _guard = CellGuard::acquire();
        let value = unsafe { &mut *self.value.get() };
        let previous = *value;
        if previous == current {
            *value = new;
            Ok(previous)
        } else {
            Err(previous)
        }
    }

    pub fn compare_exchange_weak(
        &self,
        current: u64,
        new: u64,
        success: Ordering,
        failure: Ordering,
    ) -> Result<u64, u64> {
        self.compare_exchange(current, new, success, failure)
    }

    fn update(&self, operation: impl FnOnce(u64) -> u64) -> u64 {
        let _guard = CellGuard::acquire();
        let value = unsafe { &mut *self.value.get() };
        let previous = *value;
        *value = operation(previous);
        previous
    }

    pub fn fetch_add(&self, value: u64, _order: Ordering) -> u64 {
        self.update(|current| current.wrapping_add(value))
    }
    pub fn fetch_sub(&self, value: u64, _order: Ordering) -> u64 {
        self.update(|current| current.wrapping_sub(value))
    }
    pub fn fetch_and(&self, value: u64, _order: Ordering) -> u64 {
        self.update(|current| current & value)
    }
    pub fn fetch_or(&self, value: u64, _order: Ordering) -> u64 {
        self.update(|current| current | value)
    }
    pub fn fetch_xor(&self, value: u64, _order: Ordering) -> u64 {
        self.update(|current| current ^ value)
    }
    pub fn fetch_nand(&self, value: u64, _order: Ordering) -> u64 {
        self.update(|current| !(current & value))
    }
    pub fn fetch_min(&self, value: u64, _order: Ordering) -> u64 {
        self.update(|current| current.min(value))
    }
    pub fn fetch_max(&self, value: u64, _order: Ordering) -> u64 {
        self.update(|current| current.max(value))
    }

    pub fn fetch_update(
        &self,
        set_order: Ordering,
        fetch_order: Ordering,
        mut operation: impl FnMut(u64) -> Option<u64>,
    ) -> Result<u64, u64> {
        load_order(fetch_order);
        let mut current = self.load(fetch_order);
        loop {
            let Some(next) = operation(current) else {
                return Err(current);
            };
            match self.compare_exchange_weak(current, next, set_order, fetch_order) {
                Ok(value) => return Ok(value),
                Err(value) => current = value,
            }
        }
    }
}
