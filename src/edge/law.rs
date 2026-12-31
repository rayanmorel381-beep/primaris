use crate::math::float::Float;
use crate::signal::{Mode, Signal};

pub const WAVE_SPEED: u32 = 1;

pub const EVENT_THRESHOLD: f32 = 0.5;

pub fn transport_law<T: Float>(signal: &Signal<'_, T>) -> (u32, f32, f32, bool) {
    match signal.propagation_mode() {
        Mode::Dense => (0, 0.0, 1.0, true),
        Mode::Sequential => (1, 0.0, 1.0, true),
        Mode::Wave => (
            signal.metadata().distance / WAVE_SPEED,
            signal.metadata().phase,
            signal.confidence(),
            true,
        ),
        Mode::Event => (
            0,
            signal.metadata().phase,
            1.0,
            signal.metadata().event_mask != 0 && signal.confidence() >= EVENT_THRESHOLD,
        ),
    }
}
