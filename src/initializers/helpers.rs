use super::init_core::{self, InitError, InitKind};
use super::init_guard::{init_kind_is_finite, layers_are_valid};
use crate::math::float::Float;
use crate::scratch::typed::Buf;
use core::marker::PhantomData;

pub(crate) struct InitializerOps<T> {
    _marker: PhantomData<T>,
}

impl<T: Float> InitializerOps<T> {
    pub(crate) const fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }

    pub(crate) fn initialize(
        &self,
        layers: &[usize],
        weights: &mut Buf<'_, T>,
        biases: &mut Buf<'_, T>,
        kind: InitKind<T>,
        seed: u64,
    ) -> Result<(), InitError> {
        if !init_kind_is_finite(&kind) {
            return Err(InitError::NonFinite);
        }
        self.check_layers(layers)?;
        init_core::initialize_parameters(
            layers,
            weights.as_mut_slice(),
            biases.as_mut_slice(),
            kind,
            seed,
        )
    }

    pub(crate) fn initialize_zeros(
        &self,
        layers: &[usize],
        weights: &mut Buf<'_, T>,
        biases: &mut Buf<'_, T>,
    ) -> Result<(), InitError> {
        self.check_layers(layers)?;
        init_core::initialize_parameters_zeros(
            layers,
            weights.as_mut_slice(),
            biases.as_mut_slice(),
        )
    }

    pub(crate) fn initialize_he_uniform(
        &self,
        layers: &[usize],
        weights: &mut Buf<'_, T>,
        biases: &mut Buf<'_, T>,
        seed: u64,
    ) -> Result<(), InitError> {
        self.check_layers(layers)?;
        init_core::initialize_parameters_he_uniform(
            layers,
            weights.as_mut_slice(),
            biases.as_mut_slice(),
            seed,
        )
    }

    pub(crate) fn initialize_constant(
        &self,
        layers: &[usize],
        weights: &mut Buf<'_, T>,
        biases: &mut Buf<'_, T>,
        value: T,
    ) -> Result<(), InitError> {
        self.check_layers(layers)?;
        init_core::initialize_parameters_constant(
            layers,
            weights.as_mut_slice(),
            biases.as_mut_slice(),
            value,
        )
    }

    fn check_layers(&self, layers: &[usize]) -> Result<(), InitError> {
        if layers_are_valid(layers) {
            Ok(())
        } else {
            Err(InitError::InvalidShape)
        }
    }
}
