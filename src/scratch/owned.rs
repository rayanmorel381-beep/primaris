use core::{
    alloc::GlobalAlloc,
    mem::{self, ManuallyDrop, MaybeUninit},
    ops::{Deref, DerefMut},
    ptr::{self, NonNull},
};

use super::galloc::{GateAlloc, GateAllocError};

pub struct Owned<T, A: GlobalAlloc> {
    pointer: NonNull<T>,
    allocator: GateAlloc<A>,
}

impl<T, A: GlobalAlloc> Owned<T, A> {
    pub fn try_new_uninit(allocator: A) -> Result<Owned<MaybeUninit<T>, A>, GateAllocError> {
        let allocator = GateAlloc::new(allocator, true);
        let pointer = if mem::size_of::<T>() == 0 {
            NonNull::dangling()
        } else {
            let pointer = allocator.allocate(mem::size_of::<T>(), mem::align_of::<T>())?;
            unsafe { NonNull::new_unchecked(pointer.cast()) }
        };
        Ok(Owned { pointer, allocator })
    }

    pub fn try_new(value: T, allocator: A) -> Result<Self, GateAllocError> {
        Ok(Self::try_new_uninit(allocator)?.write(value))
    }
}

impl<T, A: GlobalAlloc> Owned<MaybeUninit<T>, A> {
    pub fn write(self, value: T) -> Owned<T, A> {
        let this = ManuallyDrop::new(self);
        unsafe {
            this.pointer.as_ptr().write(MaybeUninit::new(value));
            Owned {
                pointer: this.pointer.cast(),
                allocator: ptr::read(&this.allocator),
            }
        }
    }
}

impl<T, A: GlobalAlloc> Deref for Owned<T, A> {
    type Target = T;
    fn deref(&self) -> &T {
        unsafe { self.pointer.as_ref() }
    }
}

impl<T, A: GlobalAlloc> DerefMut for Owned<T, A> {
    fn deref_mut(&mut self) -> &mut T {
        unsafe { self.pointer.as_mut() }
    }
}

impl<T, A: GlobalAlloc> Drop for Owned<T, A> {
    fn drop(&mut self) {
        unsafe {
            ptr::drop_in_place(self.pointer.as_ptr());
            if mem::size_of::<T>() != 0 {
                self.allocator
                    .deallocate(
                        self.pointer.as_ptr().cast(),
                        mem::size_of::<T>(),
                        mem::align_of::<T>(),
                    )
                    .unwrap();
            }
        }
    }
}

unsafe impl<T: Send, A: GlobalAlloc + Send> Send for Owned<T, A> {}

unsafe impl<T: Sync, A: GlobalAlloc + Sync> Sync for Owned<T, A> {}

struct SharedValue<T, A: GlobalAlloc> {
    references: super::atomic::AtomicUsize,
    allocator: GateAlloc<A>,
    value: T,
}

pub struct Shared<T, A: GlobalAlloc> {
    pointer: NonNull<SharedValue<T, A>>,
}

impl<T, A: GlobalAlloc> Shared<T, A> {
    pub fn try_new(value: T, allocator: A) -> Result<Self, GateAllocError> {
        let allocator = GateAlloc::new(allocator, true);
        let pointer = allocator.allocate(
            mem::size_of::<SharedValue<T, A>>(),
            mem::align_of::<SharedValue<T, A>>(),
        )?;
        let pointer = unsafe { NonNull::new_unchecked(pointer.cast::<SharedValue<T, A>>()) };
        unsafe {
            pointer.as_ptr().write(SharedValue {
                references: super::atomic::AtomicUsize::new(1),
                allocator,
                value,
            });
        }
        Ok(Self { pointer })
    }
    pub fn try_clone(&self) -> Result<Self, GateAllocError> {
        use super::atomic::Ordering;
        let references = unsafe { &self.pointer.as_ref().references };
        let mut count = references.load(Ordering::Relaxed);
        loop {
            if count >= isize::MAX as usize {
                return Err(GateAllocError::InvalidLayout);
            }
            match references.compare_exchange(
                count,
                count + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Ok(Self {
                        pointer: self.pointer,
                    })
                }
                Err(actual) => count = actual,
            }
        }
    }
}
impl<T, A: GlobalAlloc> Deref for Shared<T, A> {
    type Target = T;
    fn deref(&self) -> &T {
        unsafe { &self.pointer.as_ref().value }
    }
}
impl<T, A: GlobalAlloc> Drop for Shared<T, A> {
    fn drop(&mut self) {
        use super::atomic::Ordering;
        unsafe {
            let pointer = self.pointer.as_ptr();
            if (*pointer).references.fetch_sub(1, Ordering::AcqRel) != 1 {
                return;
            }
            let allocator = ptr::read(ptr::addr_of!((*pointer).allocator));
            ptr::drop_in_place(ptr::addr_of_mut!((*pointer).value));
            allocator
                .deallocate(
                    pointer.cast(),
                    mem::size_of::<SharedValue<T, A>>(),
                    mem::align_of::<SharedValue<T, A>>(),
                )
                .unwrap();
        }
    }
}

unsafe impl<T: Send + Sync, A: GlobalAlloc + Send + Sync> Send for Shared<T, A> {}

unsafe impl<T: Send + Sync, A: GlobalAlloc + Send + Sync> Sync for Shared<T, A> {}

#[cfg(test)]
mod tests {
    use super::Shared;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::{alloc::System, sync::Arc};

    #[test]
    fn shared_owners_keep_the_value_alive_until_the_last_thread_releases_it() {
        struct Value(Arc<AtomicUsize>);
        impl Drop for Value {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        let value = Shared::try_new(Value(drops.clone()), System).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let owner = value.try_clone().unwrap();
                scope.spawn(move || {
                    for _ in 0..1024 {
                        let copy = owner.try_clone().unwrap();
                        assert_eq!(copy.0.load(Ordering::SeqCst), 0);
                    }
                });
            }
            drop(value);
        });
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
