use crate::math::float::Float;
use crate::scratch::typed::Buf;
use crate::signal::{Meta, NodeId, Signal};

use super::{transport_law, Delivery};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeData {
    pub from: NodeId,
    pub to: NodeId,
    pub w_offset: usize,
    pub w_len: usize,
    pub metadata: Meta,
}

impl EdgeData {
    pub fn new(from: NodeId, to: NodeId) -> Self {
        EdgeData {
            from,
            to,
            w_offset: 0,
            w_len: 0,
            metadata: Meta::NEUTRAL,
        }
    }

    pub fn with_weights(from: NodeId, to: NodeId, w_offset: usize, w_len: usize) -> Self {
        EdgeData {
            from,
            to,
            w_offset,
            w_len,
            metadata: Meta::NEUTRAL,
        }
    }

    pub fn with_route(
        from: NodeId,
        to: NodeId,
        w_offset: usize,
        w_len: usize,
        metadata: Meta,
    ) -> Self {
        Self {
            from,
            to,
            w_offset,
            w_len,
            metadata,
        }
    }

    pub fn transport<T: Float>(&self, signal: &Signal<'_, T>) -> Delivery {
        let (delay, phase, decay, deliver) = transport_law(signal);
        Delivery {
            delay,
            phase,
            decay,
            target: self.to,
            deliver,
        }
    }

    pub fn weights<'b, 'a, T: Float>(&self, buffer: &'b Buf<'a, T>) -> Option<&'b [T]> {
        let weights = buffer.as_slice();
        let end = self.w_offset.checked_add(self.w_len)?;
        if end > weights.len() {
            return None;
        }
        Some(&weights[self.w_offset..end])
    }
}

pub trait Edge<T: Float> {
    fn transport(&self, signal: &Signal<'_, T>) -> Delivery;
}

impl<T: Float> Edge<T> for EdgeData {
    fn transport(&self, signal: &Signal<'_, T>) -> Delivery {
        EdgeData::transport(self, signal)
    }
}
