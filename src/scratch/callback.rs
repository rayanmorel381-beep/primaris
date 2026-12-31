use super::atomic::{AtomicCell, Ordering};

pub struct CallbackCell<F: Copy> {
    value: AtomicCell<Option<F>>,
}

impl<F: Copy> CallbackCell<F> {
    pub const fn new(value: Option<F>) -> Self {
        Self {
            value: AtomicCell::new(value),
        }
    }

    pub fn get(&self) -> Option<F> {
        self.value.load(Ordering::SeqCst)
    }

    pub fn set(&self, callback: Option<F>) {
        self.value.store(callback, Ordering::SeqCst);
    }

    pub fn replace(&self, callback: Option<F>) -> Option<F> {
        self.value.swap(callback, Ordering::SeqCst)
    }

    pub fn take(&self) -> Option<F> {
        self.replace(None)
    }
}

impl<F: Copy> Default for CallbackCell<F> {
    fn default() -> Self {
        Self::new(None)
    }
}
