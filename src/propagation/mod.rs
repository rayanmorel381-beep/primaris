pub(crate) mod transform;

pub use transform::{
    as_signals, make_signal, make_signals, reinterpret_signals, validate_signal, PropagationError,
    Signals,
};
