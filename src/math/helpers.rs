use super::elementwise;
use super::float::{DType, Float, Layout, MathError, BF16, E4M3, E5M2, F16, F32, F64, TF32};
use crate::scratch::carve::CarveError;
use crate::scratch::typed::Buf;
use core::marker::PhantomData;

pub(crate) fn abs_carve<T: Float>(buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
    elementwise::unary(buffer, <T as Float>::abs)
}

pub(crate) fn reciprocal_carve<T: Float>(buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
    elementwise::unary(buffer, <T as Float>::recip)
}

pub(crate) fn ldexp_carve<T: Float>(
    buffer: &mut Buf<'_, T>,
    exponent: i32,
) -> Result<usize, MathError> {
    if !(-126..=127).contains(&exponent) {
        return Err(CarveError::Overflow.into());
    }

    let factor = scale_by_power_of_two::<T>(exponent);

    elementwise::scaled(buffer, factor)
}

fn scale_by_power_of_two<T: Float>(exponent: i32) -> T {
    let mut factor = T::ONE;
    let mut remaining = exponent.unsigned_abs();
    let mut two = T::TWO;

    while remaining != 0 {
        if remaining & 1 == 1 {
            factor *= two;
        }
        two *= two;
        remaining >>= 1;
    }

    if exponent < 0 {
        T::ONE / factor
    } else {
        factor
    }
}

pub(crate) fn floorf_carve(buffer: &mut Buf<'_, F32>) -> Result<usize, MathError> {
    elementwise::unary(buffer, |value: F32| {
        F32::from_native(floorf(value.to_native()))
    })
}

pub(crate) fn floord_carve(buffer: &mut Buf<'_, F64>) -> Result<usize, MathError> {
    elementwise::unary(buffer, |value: F64| {
        F64::from_native(floord(value.to_native()))
    })
}

pub(crate) fn floorf16_carve(buffer: &mut Buf<'_, F16>) -> Result<usize, MathError> {
    elementwise::unary(buffer, |value: F16| {
        F16::from_bits((f32::from_bits(value.to_bits() as u32)).to_bits() as u16)
    })
}

pub(crate) fn floor_bf16_carve(buffer: &mut Buf<'_, BF16>) -> Result<usize, MathError> {
    elementwise::unary(buffer, |value: BF16| {
        BF16::from_bits((f32::from_bits(value.to_bits() as u32)).to_bits() as u16)
    })
}

#[inline]
pub(crate) fn floord(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let t = x as i64 as f64;
    if t > x {
        t - 1.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn floorf(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let t = x as i32 as f32;
    if t > x {
        t - 1.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn ldexpf(x: f32, exp: i32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let mant = bits & 0x007f_ffff;
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    e += exp;
    if e <= -127 {
        return 0.0;
    }
    if e >= 128 {
        return f32::INFINITY;
    }
    let new_bits = sign | (((e + 127) as u32) << 23) | mant;
    f32::from_bits(new_bits)
}

fn round_shift_right(value: u64, shift: i32) -> u64 {
    if shift <= 0 {
        return value << (-shift) as u32;
    }

    if shift >= 65 {
        return 0;
    }

    let shift = shift as u32;
    let kept = value >> shift;
    let dropped = value & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    kept + u64::from(dropped > half || (dropped == half && kept & 1 == 1))
}

fn to_f32_bits(word: u64, layout: Layout) -> u32 {
    let sign =
        ((word & layout.sign_mask()) as u32) << (31 - layout.exponent_bits - layout.fraction_bits);
    let magnitude = word & layout.magnitude_mask();

    if magnitude == 0 {
        return sign;
    }

    if layout.is_nan_word(word) {
        return sign | 0x7fc0_0000;
    }

    if layout.exponent_saturated(word) {
        return sign | f32::INFINITY.to_bits();
    }

    let exponent = ((magnitude & layout.exponent_mask()) >> layout.fraction_bits) as i32;
    let fraction = magnitude & layout.fraction_mask();
    let fraction_bits = layout.fraction_bits as i32;

    let (significand, exponent) = if exponent != 0 {
        (
            ((1u64 << fraction_bits) | fraction) << (23 - fraction_bits),
            exponent - layout.bias,
        )
    } else {
        let leading = 63 - fraction.leading_zeros() as i32;
        (
            fraction << (23 - leading) as u32,
            leading + 1 - layout.bias - fraction_bits,
        )
    };

    if exponent >= -126 {
        return sign | (((exponent + 127) as u32) << 23) | (significand as u32 & 0x007f_ffff);
    }

    let shift = -exponent - 126;

    if shift >= 64 {
        return sign;
    }

    sign | ((significand >> shift) as u32 & 0x007f_ffff)
}

fn from_f32_bits(bits: u32, layout: Layout) -> u64 {
    let sign = ((bits as u64) & 0x8000_0000) >> (31 - layout.exponent_bits - layout.fraction_bits);
    let magnitude = (bits as u64) & 0x7fff_ffff;

    if magnitude == 0 {
        return sign;
    }

    if magnitude >= 0x7f80_0000 {
        return sign
            | if magnitude > 0x7f80_0000 {
                layout.nan_word()
            } else {
                layout.overflow_word(false)
            };
    }

    let exponent_field = ((magnitude >> 23) & 0xff) as i32;
    let (significand, unbiased) = if exponent_field == 0 {
        let fraction = magnitude & 0x007f_ffff;
        let leading = 63 - fraction.leading_zeros() as i32;
        (fraction << (23 - leading) as u32, leading - 149)
    } else {
        (
            (magnitude & 0x007f_ffff) | (1u64 << 23),
            exponent_field - 127,
        )
    };

    let fraction_bits = layout.fraction_bits as i32;
    let biased = unbiased + layout.bias;

    let (shift, normal) = if biased >= 1 {
        (23 - fraction_bits, true)
    } else {
        (24 - unbiased - layout.bias - fraction_bits, false)
    };

    let rounded = round_shift_right(significand, shift);

    if !normal {
        return sign | rounded;
    }

    let (mantissa, field) = if rounded >> (fraction_bits + 1) != 0 {
        (rounded >> 1, biased as u64 + 1)
    } else {
        (rounded, biased as u64)
    };

    if field >= layout.max_exponent() {
        return sign
            | if layout.has_infinity {
                layout.exponent_mask()
            } else {
                layout.max_finite
            };
    }

    sign | (field << layout.fraction_bits) | (mantissa & layout.fraction_mask())
}

pub(crate) fn to_f32_bits_for_test(word: u64, layout: Layout) -> u32 {
    to_f32_bits(word, layout)
}

pub(crate) fn to_f32<T: Float>(value: T) -> F32 {
    let layout = T::layout();
    F32::from_bits(to_f32_bits(value.to_f64_word(), layout))
}

pub(crate) fn from_f32<T: Float>(value: F32) -> T {
    let layout = T::layout();
    T::from_f64_word(from_f32_bits(value.to_bits(), layout))
}

pub(crate) fn to_f64<T: Float>(value: T) -> F64 {
    let as_f32 = to_f32::<T>(value);

    if as_f32.is_nan() {
        return F64::from_native(f64::NAN);
    }

    F64::from_native(as_f32.to_native() as f64)
}

pub(crate) fn from_f64<T: Float>(value: F64) -> T {
    from_f32::<T>(F32::from_native(value.to_native() as f32))
}

pub(crate) fn convert<T, U>(value: T) -> U
where
    T: Float,
    U: Float,
{
    from_f32::<U>(to_f32::<T>(value))
}

pub(crate) fn byte_size_of(dtype: DType) -> usize {
    dtype.byte_size()
}

pub(crate) fn layout_of(dtype: DType) -> Layout {
    dtype.layout()
}

pub(crate) fn dtype_info(dtype: DType) -> (usize, u32, u32, i32) {
    let layout = layout_of(dtype);
    (
        byte_size_of(dtype),
        layout.exponent_bits,
        layout.fraction_bits,
        layout.bias,
    )
}

pub(crate) fn dtype_scan(dtype: DType, word: u64) -> (u64, u64, u64, u64, u64) {
    match dtype {
        DType::F32 => narrow_scan::<F32>(word),
        DType::F16 => narrow_scan::<F16>(word),
        DType::BF16 => narrow_scan::<BF16>(word),
        DType::TF32 => narrow_scan::<TF32>(word),
        DType::E4M3 => narrow_scan::<E4M3>(word),
        DType::E5M2 => narrow_scan::<E5M2>(word),
        DType::F64 => {
            let (rounded, recip, tanh) = scan_math::<F64>(word);
            (rounded, recip, tanh, word, 0)
        }
    }
}

fn narrow_scan<U: Float>(word: u64) -> (u64, u64, u64, u64, u64) {
    let value = U::from_f64_word(word);
    let (rounded, recip, tanh) = scan_math::<U>(word);
    let widened = to_f64::<U>(value).to_bits();
    let pattern = to_f32_bits_for_test(value.to_f64_word(), U::layout()) as u64;
    (rounded, recip, tanh, widened, pattern)
}

fn scan_math<U: Float>(word: u64) -> (u64, u64, u64) {
    let value = U::from_f64_word(word);
    let rounded = value.round().to_f64_word();
    let recip = value.recip().to_f64_word();
    let tanh = value.tanh().to_f64_word();
    (rounded, recip, tanh)
}

pub(crate) fn convert_buffer<T: Float, U: Float>(
    source: &Buf<'_, T>,
    target: &mut Buf<'_, U>,
) -> Result<usize, MathError> {
    let count = T::carve_count(source)?;

    if target.len() < count {
        return Err(CarveError::SizeMismatch.into());
    }

    for index in 0..count {
        let value = T::carve_read(source, index)?;
        U::carve_write(target, index, convert(value))?;
    }

    Ok(count)
}

#[inline]
pub(crate) fn ldexpd(x: f64, exp: i32) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000u64;
    let mant = bits & 0x000f_ffff_ffff_ffffu64;
    let mut e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    e += exp;
    if e <= -1023 {
        return 0.0;
    }
    if e >= 1024 {
        return f64::INFINITY;
    }
    let new_bits = sign | (((e + 1023) as u64) << 52) | mant;
    f64::from_bits(new_bits)
}

pub(crate) struct MathOps<T> {
    _marker: PhantomData<T>,
}

impl<T: Float> MathOps<T> {
    pub(crate) const fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }

    pub(crate) fn abs(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        abs_carve(buffer)
    }

    pub(crate) fn recip(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        reciprocal_carve(buffer)
    }

    pub(crate) fn ldexp(&self, buffer: &mut Buf<'_, T>, exponent: i32) -> Result<usize, MathError> {
        ldexp_carve(buffer, exponent)
    }

    pub(crate) fn exp(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::exp_log::exp_carve(buffer)
    }

    pub(crate) fn ln(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::exp_log::ln_carve(buffer)
    }

    pub(crate) fn sqrt(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::roots::sqrt_carve(buffer)
    }

    pub(crate) fn sin(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::trig::sin_carve(buffer)
    }

    pub(crate) fn cos(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::trig::cos_carve(buffer)
    }

    pub(crate) fn tanh(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::trig::tanh_carve(buffer)
    }

    pub(crate) fn relu(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::logistic::relu_carve(buffer)
    }

    pub(crate) fn sigmoid(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::logistic::sigmoid_carve(buffer)
    }

    pub(crate) fn round(&self, buffer: &mut Buf<'_, T>) -> Result<usize, MathError> {
        super::rounding::round_carve(buffer)
    }

    pub(crate) fn pow(&self, buffer: &mut Buf<'_, T>, exponent: T) -> Result<usize, MathError> {
        super::power::pow_carve(buffer, exponent)
    }

    pub(crate) fn convert_into<U: Float>(
        &self,
        source: &Buf<'_, T>,
        target: &mut Buf<'_, U>,
    ) -> Result<usize, MathError> {
        convert_buffer(source, target)
    }

    pub(crate) fn floor_f32(&self, buffer: &mut Buf<'_, F32>) -> Result<usize, MathError> {
        floorf_carve(buffer)
    }

    pub(crate) fn floor_f64(&self, buffer: &mut Buf<'_, F64>) -> Result<usize, MathError> {
        floord_carve(buffer)
    }

    pub(crate) fn floor_f16(&self, buffer: &mut Buf<'_, F16>) -> Result<usize, MathError> {
        floorf16_carve(buffer)
    }

    pub(crate) fn floor_bf16(&self, buffer: &mut Buf<'_, BF16>) -> Result<usize, MathError> {
        floor_bf16_carve(buffer)
    }

    pub(crate) fn recip_into(
        &self,
        source: &Buf<'_, T>,
        target: &mut Buf<'_, T>,
    ) -> Result<usize, MathError> {
        elementwise::unary_into(source, target, <T as Float>::recip)
    }

    pub(crate) fn binary_add(
        &self,
        left: &mut Buf<'_, T>,
        right: &Buf<'_, T>,
    ) -> Result<usize, MathError> {
        elementwise::binary(left, right, core::ops::Add::add)
    }

    pub(crate) fn clamp(
        &self,
        buffer: &mut Buf<'_, T>,
        low: T,
        high: T,
    ) -> Result<usize, MathError> {
        elementwise::clamped(buffer, low, high)
    }
}
