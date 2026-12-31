use crate::math::float::Float;

pub(crate) struct DenseTensor<'a, T> {
    data: &'a mut [T],
    shape: [usize; 5],
}

impl<'a, T: Float> DenseTensor<'a, T> {
    pub(crate) fn from_slice(data: &'a mut [T], shape: [usize; 5]) -> Option<Self> {
        let len = shape.iter().fold(1usize, |a, &d| a.saturating_mul(d));

        if len == 0 || data.len() != len {
            return None;
        }

        Some(Self { data, shape })
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        self.data
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }

    pub(crate) fn shape(&self) -> [usize; 5] {
        self.shape
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}
