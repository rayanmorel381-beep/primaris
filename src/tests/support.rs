#[repr(align(8))]
pub(crate) struct Aligned<const N: usize>(pub(crate) [u8; N]);

pub(crate) const CLASSES: &[usize] = &[16, 32, 64, 128];
