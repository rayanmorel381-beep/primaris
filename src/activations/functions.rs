use crate::math::float::Float;

pub(crate) fn identity<T: Float>(x: T) -> T {
    x
}

pub(crate) fn softmax_output<T: Float>(x: T) -> T {
    x
}
