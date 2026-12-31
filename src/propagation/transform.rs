use crate::math::float::Float;
use crate::scratch::typed::Buf;
use crate::signal::{Meta, Mode, NodeId, Signal, Tick};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropagationError {
    EmptyPayload,
    NonFinitePayload,
    InvalidConfidence,
    BufferTooSmall,
}

#[derive(Clone, Copy)]
pub struct Signals<'a, T: Float> {
    signals: &'a [Signal<'a, T>],
}

impl<'a, T: Float> Signals<'a, T> {
    pub fn as_signals(&self) -> &'a [Signal<'a, T>] {
        self.signals
    }

    pub fn len(&self) -> usize {
        self.signals.len()
    }

    pub fn is_empty(&self) -> bool {
        self.signals.is_empty()
    }
}

pub fn make_signal<'a, T: Float>(
    payload: Buf<'a, T>,
    timestamp: Tick,
    origin: NodeId,
    propagation_mode: Mode,
    confidence: f32,
    metadata: Meta,
) -> Result<Signal<'a, T>, PropagationError> {
    Signal::new(
        payload,
        timestamp,
        confidence,
        origin,
        propagation_mode,
        metadata,
    )
}

pub fn validate_signal<T: Float>(signal: &Signal<'_, T>) -> Result<(), PropagationError> {
    signal.validate()
}

pub fn make_signals<'a, T: Float>(
    signals: &'a [Signal<'a, T>],
) -> Result<Signals<'a, T>, PropagationError> {
    for signal in signals {
        validate_signal(signal)?;
    }
    Ok(Signals { signals })
}

pub fn as_signals<'a, T: Float>(signals: &'a Signals<'a, T>) -> &'a [Signal<'a, T>] {
    signals.as_signals()
}

pub fn reinterpret_signals<T: Float>(
    signals: &mut [Signal<'_, T>],
    propagation_mode: Mode,
) -> Result<usize, PropagationError> {
    for signal in signals.iter_mut() {
        validate_signal(signal)?;
        signal.set_propagation_mode(propagation_mode);
    }
    Ok(signals.len())
}
