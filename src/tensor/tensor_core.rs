use super::TensorLayout;
use crate::math::float::Float;
use core::fmt;

pub struct TensorView<'a, T: Float> {
    pub data: &'a mut [T],
    pub shape: [usize; 5],
}

impl<'a, T: Float> TensorView<'a, T> {
    pub fn is_valid_layout(&self) -> bool {
        self.checked_len() == Some(self.data.len())
    }

    pub fn len(&self) -> usize {
        self.checked_len().unwrap_or(0)
    }

    fn checked_len(&self) -> Option<usize> {
        TensorLayout::element_count(self.shape)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn idx_linear(&self, n: usize, c: usize, d: usize, h: usize, w: usize) -> Option<usize> {
        let index = TensorLayout::contiguous_index(self.shape, [n, c, d, h, w])?;
        (index < self.data.len()).then_some(index)
    }

    pub fn get(&self, n: usize, c: usize, d: usize, h: usize, w: usize) -> Option<T> {
        let i = self.idx_linear(n, c, d, h, w)?;
        Some(self.data[i])
    }

    pub fn get_mut(&mut self, n: usize, c: usize, d: usize, h: usize, w: usize) -> Option<&mut T> {
        let i = self.idx_linear(n, c, d, h, w)?;
        Some(&mut self.data[i])
    }

    pub fn as_ptr(&self) -> *const T {
        self.data.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.data.as_mut_ptr()
    }
}

impl<'a, T: Float> fmt::Debug for TensorView<'a, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorView")
            .field("shape", &self.shape)
            .finish()
    }
}
