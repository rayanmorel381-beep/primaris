pub(crate) mod meta;
pub(crate) mod mode;
pub(crate) mod node_id;
pub(crate) mod tick;

pub use meta::Meta;
pub use mode::Mode;
pub use node_id::NodeId;
pub use tick::Tick;

use crate::math::float::Float;
use crate::propagation::PropagationError;
use crate::scratch::typed::Buf;

pub struct Signal<'a, T: Float> {
    payload: Buf<'a, T>,
    timestamp: Tick,
    confidence: f32,
    origin: NodeId,
    propagation_mode: Mode,
    metadata: Meta,
}

impl<'a, T: Float> Signal<'a, T> {
    pub fn new(
        payload: Buf<'a, T>,
        timestamp: Tick,
        confidence: f32,
        origin: NodeId,
        propagation_mode: Mode,
        metadata: Meta,
    ) -> Result<Self, PropagationError> {
        let signal = Signal {
            payload,
            timestamp,
            confidence,
            origin,
            propagation_mode,
            metadata,
        };
        signal.validate()?;
        Ok(signal)
    }

    pub fn emitted(
        payload: Buf<'a, T>,
        timestamp: Tick,
        origin: NodeId,
        propagation_mode: Mode,
    ) -> Result<Self, PropagationError> {
        Self::new(
            payload,
            timestamp,
            1.0,
            origin,
            propagation_mode,
            Meta::NEUTRAL,
        )
    }

    pub fn validate(&self) -> Result<(), PropagationError> {
        if self.payload.is_empty() {
            return Err(PropagationError::EmptyPayload);
        }
        if self
            .payload
            .as_slice()
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(PropagationError::NonFinitePayload);
        }
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(PropagationError::InvalidConfidence);
        }
        Ok(())
    }

    pub fn width(&self) -> usize {
        self.payload.len()
    }

    pub fn data(&self) -> &[T] {
        self.payload.as_slice()
    }

    pub fn timestamp(&self) -> Tick {
        self.timestamp
    }

    pub fn confidence(&self) -> f32 {
        self.confidence
    }

    pub fn origin(&self) -> NodeId {
        self.origin
    }

    pub fn propagation_mode(&self) -> Mode {
        self.propagation_mode
    }

    pub fn metadata(&self) -> Meta {
        self.metadata
    }

    pub fn set_propagation_mode(&mut self, mode: Mode) {
        self.propagation_mode = mode;
    }
}
