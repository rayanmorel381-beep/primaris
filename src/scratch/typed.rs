use core::marker::PhantomData;
use core::slice;

use crate::scratch::carve::{Carve, CarveError};

pub struct Buf<'a, T> {
    ptr: *mut T,
    len: usize,
    marker: PhantomData<&'a mut T>,
}

impl<'a, T> Buf<'a, T> {
    pub fn from_carve(mut carve: Carve<'a>) -> Result<Self, CarveError> {
        let size = core::mem::size_of::<T>();
        let alignment = core::mem::align_of::<T>();

        let address = carve.as_mut_ptr() as usize;

        if alignment != 0 && !address.is_multiple_of(alignment) {
            return Err(CarveError::Misaligned);
        }

        if carve.is_empty() {
            return Err(CarveError::SizeMismatch);
        }

        if size != 0 && !carve.len().is_multiple_of(size) {
            return Err(CarveError::SizeMismatch);
        }

        let len = carve.len().checked_div(size).unwrap_or(0);

        Ok(Self {
            ptr: address as *mut T,
            len,
            marker: PhantomData,
        })
    }

    pub fn from_slice(slice: &'a mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            marker: PhantomData,
        }
    }

    pub fn from_bytes(bytes: &'a mut [u8]) -> Result<Self, CarveError> {
        let size = core::mem::size_of::<T>();
        let alignment = core::mem::align_of::<T>();
        let address = bytes.as_mut_ptr() as usize;

        if alignment != 0 && !address.is_multiple_of(alignment) {
            return Err(CarveError::Misaligned);
        }

        if size == 0 {
            return Ok(Self {
                ptr: address as *mut T,
                len: 0,
                marker: PhantomData,
            });
        }

        if !bytes.len().is_multiple_of(size) {
            return Err(CarveError::SizeMismatch);
        }

        Ok(Self {
            ptr: bytes.as_mut_ptr() as *mut T,
            len: bytes.len() / size,
            marker: PhantomData,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
    pub fn split_at_mut(&mut self, mid: usize) -> Option<(&mut [T], &mut [T])> {
        if mid > self.len {
            return None;
        }

        Some(self.as_mut_slice().split_at_mut(mid))
    }
}
