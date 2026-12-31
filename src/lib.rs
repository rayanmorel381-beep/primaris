#![no_std]

#[cfg(test)]
extern crate std;

pub(crate) mod base;
pub(crate) mod edge;
pub(crate) mod initializers;
pub(crate) mod memory;
pub(crate) mod node;
pub(crate) mod propagation;
pub(crate) mod routing;
pub(crate) mod signal;
pub(crate) mod tensor;

pub mod activations;
pub mod math;
pub mod scratch;

pub use crate::base::Base;
pub use math::float::{DType, Float, Layout, BF16, E4M3, E5M2, F16, F32, F64, TF32};
pub use scratch::*;
pub use tensor::{ConvolutionChannels, ConvolutionGeometry, TensorLayout, TensorView};

#[cfg(test)]
pub(crate) mod tests;
