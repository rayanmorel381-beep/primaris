use super::functions::{identity, softmax_output};
use super::numeric_guard::validate_activation_outputs;
use crate::math::elementwise;
use crate::math::float::{Float, MathError};
use crate::scratch::typed::Buf;
use core::marker::PhantomData;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationKind {
    Identity,
    Relu,
    Sigmoid,
    Tanh,
    SoftmaxOutput,
}

impl ActivationKind {
    pub(crate) fn op<T: Float>(self) -> fn(T) -> T {
        match self {
            ActivationKind::Identity => identity,
            ActivationKind::Relu => <T as Float>::relu,
            ActivationKind::Sigmoid => <T as Float>::sigmoid,
            ActivationKind::Tanh => <T as Float>::tanh,
            ActivationKind::SoftmaxOutput => softmax_output,
        }
    }

    pub(crate) fn apply<T: Float>(self, x: T) -> T {
        (self.op())(x)
    }

    pub(crate) fn apply_in_place<T: Float>(
        self,
        buffer: &mut Buf<'_, T>,
    ) -> Result<usize, MathError> {
        self.apply_rows(buffer, 1)
    }

    pub(crate) fn apply_rows<T: Float>(
        self,
        buffer: &mut Buf<'_, T>,
        rows: usize,
    ) -> Result<usize, MathError> {
        match self {
            ActivationKind::SoftmaxOutput => crate::math::float::carve_softmax_rows(buffer, rows),
            _ => elementwise::unary(buffer, self.op()),
        }
    }
}

pub struct ActivationOps<T> {
    _marker: PhantomData<T>,
}

impl<T: Float> ActivationOps<T> {
    pub(crate) const fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }

    pub(crate) fn apply(
        &self,
        kind: ActivationKind,
        buffer: &mut Buf<'_, T>,
    ) -> Result<usize, MathError> {
        kind.apply_in_place(buffer)
    }

    pub(crate) fn apply_rows(
        &self,
        kind: ActivationKind,
        buffer: &mut Buf<'_, T>,
        rows: usize,
    ) -> Result<usize, MathError> {
        kind.apply_rows(buffer, rows)
    }

    pub(crate) fn validate(
        &self,
        kind: ActivationKind,
        buffer: &Buf<'_, T>,
    ) -> Result<usize, MathError> {
        validate_activation_outputs(kind, buffer)
    }
}
