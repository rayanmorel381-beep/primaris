use crate::math::float::Float;
use crate::signal::{Signal, Tick};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeError {
    EmptyInbox,
    InvalidSignal,
    OutputTooSmall,
}

pub trait Node<T: Float> {
    fn update<'a>(&mut self, inbox: &'a [Signal<'a, T>]) -> Result<Signal<'a, T>, NodeError>;

    fn learn(&mut self, _gradient: &[Signal<'_, T>]) -> Result<(), NodeError> {
        Ok(())
    }

    fn synchronize(&mut self, _tick: Tick) {}
}
