use core::{
    alloc::{GlobalAlloc, Layout},
    ops::{Deref, DerefMut},
    ptr::{self, NonNull},
    slice,
};

use super::galloc::{GateAlloc, GateAllocError};

pub struct Vector<T, A: GlobalAlloc> {
    pointer: NonNull<T>,
    length: usize,
    capacity: usize,
    allocator: GateAlloc<A>,
}

impl<T, A: GlobalAlloc> Vector<T, A> {
    pub const fn new(allocator: A) -> Self {
        Self {
            pointer: NonNull::dangling(),
            length: 0,
            capacity: if core::mem::size_of::<T>() == 0 {
                usize::MAX
            } else {
                0
            },
            allocator: GateAlloc::new(allocator, true),
        }
    }

    pub fn try_with_capacity(capacity: usize, allocator: A) -> Result<Self, GateAllocError> {
        let mut result = Self::new(allocator);
        result.try_reserve_exact(capacity)?;
        Ok(result)
    }

    pub fn try_from_iter(
        values: impl IntoIterator<Item = T>,
        allocator: A,
    ) -> Result<Self, GateAllocError> {
        let values = values.into_iter();
        let mut result = Self::try_with_capacity(values.size_hint().0, allocator)?;
        for value in values {
            result.try_push(value)?;
        }
        Ok(result)
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn as_ptr(&self) -> *const T {
        self.pointer.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.pointer.as_ptr()
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.pointer.as_ptr(), self.length) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.pointer.as_ptr(), self.length) }
    }

    pub fn try_reserve(&mut self, additional: usize) -> Result<(), GateAllocError> {
        self.reserve(additional, false)
    }

    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<(), GateAllocError> {
        self.reserve(additional, true)
    }

    fn reserve(&mut self, additional: usize, exact: bool) -> Result<(), GateAllocError> {
        let required = self
            .length
            .checked_add(additional)
            .ok_or(GateAllocError::InvalidLayout)?;
        if required <= self.capacity {
            return Ok(());
        }
        let maximum = isize::MAX as usize / core::mem::size_of::<T>();
        let capacity = if exact {
            required
        } else {
            required.max(self.capacity.saturating_mul(2).min(maximum))
        };
        let layout = Layout::array::<T>(capacity).map_err(|_| GateAllocError::InvalidLayout)?;
        let pointer = self
            .allocator
            .allocate(layout.size(), layout.align())?
            .cast::<T>();
        unsafe { ptr::copy_nonoverlapping(self.pointer.as_ptr(), pointer, self.length) };
        if self.capacity != 0 {
            unsafe {
                self.allocator
                    .deallocate(
                        self.pointer.as_ptr().cast(),
                        self.capacity * core::mem::size_of::<T>(),
                        core::mem::align_of::<T>(),
                    )
                    .unwrap();
            }
        }
        self.pointer = unsafe { NonNull::new_unchecked(pointer) };
        self.capacity = capacity;
        Ok(())
    }

    pub fn try_push(&mut self, value: T) -> Result<(), GateAllocError> {
        self.try_reserve(1)?;
        unsafe { self.pointer.as_ptr().add(self.length).write(value) };
        self.length += 1;
        Ok(())
    }

    pub fn truncate(&mut self, length: usize) {
        if length >= self.length {
            return;
        }
        let removed = self.length - length;
        self.length = length;
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.pointer.as_ptr().add(length),
                removed,
            ));
        }
    }

    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// # Safety
    /// `length` must not exceed the allocated capacity and every element in
    /// the range `0..length` must be properly initialized and valid as `T`.
    /// Shrinking does not drop removed elements; callers remain responsible for
    /// any required destruction or ownership transfer of those elements.
    pub unsafe fn set_len(&mut self, length: usize) {
        assert!(length <= self.capacity);
        self.length = length;
    }
}

impl<T, A: GlobalAlloc> Deref for Vector<T, A> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, A: GlobalAlloc> DerefMut for Vector<T, A> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<'a, T, A: GlobalAlloc> IntoIterator for &'a Vector<T, A> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T, A: GlobalAlloc> IntoIterator for &'a mut Vector<T, A> {
    type Item = &'a mut T;
    type IntoIter = slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T, A: GlobalAlloc> Drop for Vector<T, A> {
    fn drop(&mut self) {
        self.clear();
        if self.capacity != 0 && core::mem::size_of::<T>() != 0 {
            unsafe {
                self.allocator
                    .deallocate(
                        self.pointer.as_ptr().cast(),
                        self.capacity * core::mem::size_of::<T>(),
                        core::mem::align_of::<T>(),
                    )
                    .unwrap();
            }
        }
    }
}

unsafe impl<T: Send, A: GlobalAlloc + Send> Send for Vector<T, A> {}

unsafe impl<T: Sync, A: GlobalAlloc + Sync> Sync for Vector<T, A> {}
