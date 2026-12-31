use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::slice;

pub struct SyncMutPtr<T> {
    ptr: UnsafeCell<*mut T>,
    marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    pub const fn new(ptr: *mut T) -> Self {
        Self {
            ptr: UnsafeCell::new(ptr),
            marker: PhantomData,
        }
    }

    pub fn get(&self) -> *mut T {
        unsafe { *self.ptr.get() }
    }

    pub fn set(&self, ptr: *mut T) {
        unsafe {
            *self.ptr.get() = ptr;
        }
    }

    #[inline]
    /// # Safety
    /// The stored pointer must be non-null, correctly aligned, and valid for one
    /// initialized `T` for the lifetime of the returned reference. Access must be
    /// exclusive; no other references or concurrent pointer changes may conflict.
    pub unsafe fn as_mut(&mut self) -> &mut T {
        &mut *self.get()
    }
}

pub struct SyncSlice<T> {
    ptr: UnsafeCell<*mut T>,
    len: UnsafeCell<usize>,
    marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for SyncSlice<T> {}
unsafe impl<T: Send> Sync for SyncSlice<T> {}

impl<T> SyncSlice<T> {
    pub const fn new(ptr: *mut T, len: usize) -> Self {
        Self {
            ptr: UnsafeCell::new(ptr),
            len: UnsafeCell::new(len),
            marker: PhantomData,
        }
    }

    pub fn len(&self) -> usize {
        unsafe { *self.len.get() }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self) -> *mut T {
        unsafe { *self.ptr.get() }
    }

    pub fn set(&self, ptr: *mut T, len: usize) {
        unsafe {
            *self.ptr.get() = ptr;
            *self.len.get() = len;
        }
    }

    #[inline]
    /// # Safety
    /// The stored pointer must be non-null, aligned even for an empty slice, and
    /// valid for `len()` consecutive initialized `T` values in one allocation. The
    /// byte length must be at most `isize::MAX`. Neither the data nor the stored
    /// pointer and length may be modified incompatibly during the borrow.
    pub unsafe fn as_slice(&self) -> &[T] {
        slice::from_raw_parts(self.get(), self.len())
    }

    #[inline]
    /// # Safety
    /// The stored pointer must be non-null, aligned even for an empty slice, and
    /// valid for `len()` consecutive initialized `T` values in one allocation. The
    /// byte length must be at most `isize::MAX`. The data must remain exclusively
    /// accessible for the borrow; no conflicting aliases or concurrent changes.
    pub unsafe fn as_mut_slice(&mut self) -> &mut [T] {
        slice::from_raw_parts_mut(self.get(), self.len())
    }
}
