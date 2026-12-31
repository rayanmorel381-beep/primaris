use super::exp_log::{expd, expf, lnd, lnf};
use super::logistic::{sigmoidd, sigmoidf};
use super::power::{powd, powf};
use super::roots::{sqrtd, sqrtf};
use super::rounding::{roundd, roundf};
use super::trig::{cosd, cosf, sind, sinf, tanhd, tanhf};
use crate::scratch::carve::{Carve, CarveError};
use crate::scratch::typed::Buf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub(crate) exponent_bits: u32,
    pub(crate) fraction_bits: u32,
    pub(crate) bias: i32,
    pub(crate) has_infinity: bool,
    pub(crate) max_finite: u64,
    pub(crate) storage_shift: u32,
}

impl Layout {
    pub(crate) const fn new(
        exponent_bits: u32,
        fraction_bits: u32,
        bias: i32,
        has_infinity: bool,
        max_finite: u64,
    ) -> Self {
        Self {
            exponent_bits,
            fraction_bits,
            bias,
            has_infinity,
            max_finite,
            storage_shift: 0,
        }
    }

    pub(crate) const fn shifted(
        exponent_bits: u32,
        fraction_bits: u32,
        bias: i32,
        has_infinity: bool,
        max_finite: u64,
        storage_shift: u32,
    ) -> Self {
        Self {
            exponent_bits,
            fraction_bits,
            bias,
            has_infinity,
            max_finite,
            storage_shift,
        }
    }

    pub(crate) const fn pack(self, storage: u64) -> u64 {
        storage >> self.storage_shift
    }

    pub(crate) const fn unpack(self, packed: u64) -> u64 {
        packed << self.storage_shift
    }

    pub(crate) const fn storage_sign_mask(self) -> u64 {
        1u64 << (self.exponent_bits + self.fraction_bits + self.storage_shift)
    }

    pub(crate) const fn sign_mask(self) -> u64 {
        1u64 << (self.exponent_bits + self.fraction_bits)
    }

    pub(crate) const fn exponent_mask(self) -> u64 {
        ((1u64 << self.exponent_bits) - 1) << self.fraction_bits
    }

    pub(crate) const fn fraction_mask(self) -> u64 {
        (1u64 << self.fraction_bits) - 1
    }

    pub(crate) const fn max_exponent(self) -> u64 {
        (1u64 << self.exponent_bits) - 1
    }

    pub(crate) const fn is_negative(self, word: u64) -> bool {
        word & self.sign_mask() != 0
    }

    pub(crate) const fn exponent_saturated(self, word: u64) -> bool {
        self.has_infinity && (word & self.exponent_mask()) == self.exponent_mask()
    }

    pub(crate) const fn is_nan_word(self, word: u64) -> bool {
        if self.has_infinity {
            (word & self.exponent_mask()) == self.exponent_mask()
                && (word & self.fraction_mask()) != 0
        } else {
            word & self.magnitude_mask() == self.nan_word()
        }
    }

    pub(crate) const fn is_finite_word(self, word: u64) -> bool {
        if self.has_infinity {
            (word & self.exponent_mask()) != self.exponent_mask()
        } else {
            word & self.magnitude_mask() != self.nan_word()
        }
    }

    pub(crate) const fn magnitude_mask(self) -> u64 {
        !self.sign_mask()
    }

    pub(crate) const fn nan_word(self) -> u64 {
        if self.has_infinity {
            self.exponent_mask() | self.fraction_mask()
        } else {
            self.max_finite + 1
        }
    }

    pub(crate) const fn overflow_word(self, negative: bool) -> u64 {
        let magnitude = if self.has_infinity {
            self.exponent_mask()
        } else {
            self.max_finite
        };
        if negative {
            magnitude | self.sign_mask()
        } else {
            magnitude
        }
    }

    pub const fn infinity_word(self, negative: bool) -> u64 {
        self.overflow_word(negative)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DType {
    F32 = 0,
    F64 = 1,
    F16 = 2,
    BF16 = 3,
    TF32 = 4,
    E4M3 = 5,
    E5M2 = 6,
}

impl DType {
    pub const ALL: [DType; 7] = [
        DType::F32,
        DType::F64,
        DType::F16,
        DType::BF16,
        DType::TF32,
        DType::E4M3,
        DType::E5M2,
    ];

    pub const fn tag(self) -> u8 {
        self as u8
    }

    pub const fn from_tag(tag: u8) -> Option<DType> {
        match tag {
            0 => Some(DType::F32),
            1 => Some(DType::F64),
            2 => Some(DType::F16),
            3 => Some(DType::BF16),
            4 => Some(DType::TF32),
            5 => Some(DType::E4M3),
            6 => Some(DType::E5M2),
            _ => None,
        }
    }

    pub const fn byte_size(self) -> usize {
        match self {
            DType::F32 | DType::TF32 => 4,
            DType::F64 => 8,
            DType::F16 | DType::BF16 => 2,
            DType::E4M3 | DType::E5M2 => 1,
        }
    }

    pub const fn layout(self) -> Layout {
        match self {
            DType::F32 => Layout::new(8, 23, 127, true, 0x7f_7f_ff_ff),
            DType::F64 => Layout::new(11, 52, 1023, true, 0x7f_ef_ff_ff_ff_ff_ff),
            DType::F16 => Layout::new(5, 10, 15, true, 0x7b_ff),
            DType::BF16 => Layout::new(8, 7, 127, true, 0x7f_7f),
            DType::TF32 => Layout::shifted(8, 10, 127, true, 0x00_3f_bf_ff, 13),
            DType::E4M3 => Layout::new(4, 3, 7, false, 0x7e),
            DType::E5M2 => Layout::new(5, 2, 15, true, 0x7b),
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct F32(u32);

impl F32 {
    pub(crate) const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    pub const fn to_bits(self) -> u32 {
        self.0
    }

    pub(crate) const fn to_native(self) -> f32 {
        f32::from_bits(self.0)
    }

    pub(crate) const fn from_native(value: f32) -> Self {
        Self(value.to_bits())
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct F64(u64);

impl F64 {
    pub(crate) const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    pub const fn to_bits(self) -> u64 {
        self.0
    }

    pub(crate) const fn to_native(self) -> f64 {
        f64::from_bits(self.0)
    }

    pub(crate) const fn from_native(value: f64) -> Self {
        Self(value.to_bits())
    }
}

pub trait Float:
    Copy
    + PartialOrd
    + Send
    + Sync
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Div<Output = Self>
    + core::ops::Neg<Output = Self>
    + core::ops::AddAssign
    + core::ops::SubAssign
    + core::ops::MulAssign
    + core::ops::DivAssign
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    const TWO: Self;
    const NEG_INF: Self;
    const POS_INF: Self;
    const EPSILON: Self;

    fn abs(self) -> Self;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;

    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tanh(self) -> Self;
    fn relu(self) -> Self;
    fn sigmoid(self) -> Self;
    fn powf(self, other: Self) -> Self;
    fn round(self) -> Self;
    fn recip(self) -> Self;
    fn from_usize(n: usize) -> Self;
    fn from_f64(x: f64) -> Self;
    fn from_f32(x: f32) -> Self;

    const BYTE_SIZE: usize;
    const DTYPE_TAG: u8;
    fn layout() -> Layout;
    fn dtype() -> DType;
    fn to_f64_word(self) -> u64;
    fn from_f64_word(word: u64) -> Self;
    fn write_le_bytes(self, out: &mut [u8]);
    fn from_le_bytes(bytes: &[u8]) -> Self;

    fn carve_count(buffer: &Buf<'_, Self>) -> Result<usize, CarveError> {
        if buffer.is_empty() {
            return Err(CarveError::SizeMismatch);
        }

        Ok(buffer.len())
    }

    fn carve_fill(buffer: &mut Buf<'_, Self>, value: Self) -> Result<usize, CarveError> {
        let count = Self::carve_count(buffer)?;

        for slot in buffer.as_mut_slice() {
            *slot = value;
        }

        Ok(count)
    }

    fn carve_map(
        buffer: &mut Buf<'_, Self>,
        op: impl Fn(Self) -> Self,
    ) -> Result<usize, CarveError> {
        let count = Self::carve_count(buffer)?;

        for slot in buffer.as_mut_slice() {
            *slot = op(*slot);
        }

        Ok(count)
    }

    fn carve_read(buffer: &Buf<'_, Self>, index: usize) -> Result<Self, CarveError> {
        if index >= buffer.len() {
            return Err(CarveError::OutOfMemory);
        }

        Ok(buffer.as_slice()[index])
    }

    fn carve_write(
        buffer: &mut Buf<'_, Self>,
        index: usize,
        value: Self,
    ) -> Result<(), CarveError> {
        if index >= buffer.len() {
            return Err(CarveError::OutOfMemory);
        }

        buffer.as_mut_slice()[index] = value;

        Ok(())
    }

    fn carve_dot(left: &Buf<'_, Self>, right: &Buf<'_, Self>) -> Result<Self, CarveError> {
        if left.len() != right.len() {
            return Err(CarveError::SizeMismatch);
        }

        let mut total = Self::ZERO;

        for (left_value, right_value) in left.as_slice().iter().zip(right.as_slice()) {
            total += *left_value * *right_value;
        }

        Ok(total)
    }

    fn carve_sum(buffer: &Buf<'_, Self>) -> Result<Self, CarveError> {
        let mut total = Self::ZERO;

        for value in buffer.as_slice() {
            total += *value;
        }

        Ok(total)
    }

    fn carve_write_le_bytes(
        &self,
        bytes: &mut Buf<'_, u8>,
        index: usize,
    ) -> Result<(), CarveError> {
        let start = match index.checked_mul(Self::BYTE_SIZE) {
            Some(start) => start,
            None => return Err(CarveError::SizeMismatch),
        };

        let end = match start.checked_add(Self::BYTE_SIZE) {
            Some(end) => end,
            None => return Err(CarveError::SizeMismatch),
        };

        if end > bytes.len() {
            return Err(CarveError::SizeMismatch);
        }

        self.write_le_bytes(&mut bytes.as_mut_slice()[start..end]);

        Ok(())
    }

    fn carve_from_le_bytes(bytes: &Buf<'_, u8>, index: usize) -> Result<Self, CarveError> {
        let start = match index.checked_mul(Self::BYTE_SIZE) {
            Some(start) => start,
            None => return Err(CarveError::SizeMismatch),
        };

        let end = match start.checked_add(Self::BYTE_SIZE) {
            Some(end) => end,
            None => return Err(CarveError::SizeMismatch),
        };

        if end > bytes.len() {
            return Err(CarveError::SizeMismatch);
        }

        Ok(Self::from_le_bytes(&bytes.as_slice()[start..end]))
    }
}

impl Float for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const TWO: Self = 2.0;
    const NEG_INF: Self = f32::NEG_INFINITY;
    const POS_INF: Self = f32::INFINITY;
    const EPSILON: Self = f32::EPSILON;
    const BYTE_SIZE: usize = 4;
    const DTYPE_TAG: u8 = 0;

    fn abs(self) -> Self {
        self.abs()
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    fn max(self, other: Self) -> Self {
        self.max(other)
    }
    fn min(self, other: Self) -> Self {
        self.min(other)
    }
    fn sqrt(self) -> Self {
        crate::math::roots::sqrtf(self)
    }
    fn exp(self) -> Self {
        crate::math::exp_log::expf(self)
    }
    fn ln(self) -> Self {
        crate::math::exp_log::lnf(self)
    }
    fn sin(self) -> Self {
        crate::math::trig::sinf(self)
    }
    fn cos(self) -> Self {
        crate::math::trig::cosf(self)
    }
    fn tanh(self) -> Self {
        crate::math::trig::tanhf(self)
    }
    fn relu(self) -> Self {
        self.max(0.0)
    }
    fn sigmoid(self) -> Self {
        1.0 / (1.0 + (-self).exp())
    }
    fn powf(self, n: Self) -> Self {
        crate::math::power::powf(self, n)
    }
    fn round(self) -> Self {
        crate::math::rounding::roundf(self)
    }
    fn recip(self) -> Self {
        1.0 / self
    }
    fn from_usize(n: usize) -> Self {
        n as f32
    }
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn from_f32(x: f32) -> Self {
        x
    }

    fn layout() -> Layout {
        Layout::new(8, 23, 127, true, 0x7f7fffff)
    }
    fn dtype() -> DType {
        DType::F32
    }
    fn to_f64_word(self) -> u64 {
        self.to_bits() as u64
    }
    fn from_f64_word(word: u64) -> Self {
        Self::from_bits(word as u32)
    }
    fn write_le_bytes(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    fn from_le_bytes(bytes: &[u8]) -> Self {
        f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}

impl Float for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const TWO: Self = 2.0;
    const NEG_INF: Self = f64::NEG_INFINITY;
    const POS_INF: Self = f64::INFINITY;
    const EPSILON: Self = f64::EPSILON;
    const BYTE_SIZE: usize = 8;
    const DTYPE_TAG: u8 = 1;

    fn abs(self) -> Self {
        self.abs()
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    fn max(self, other: Self) -> Self {
        self.max(other)
    }
    fn min(self, other: Self) -> Self {
        self.min(other)
    }
    fn sqrt(self) -> Self {
        crate::math::roots::sqrtd(self)
    }
    fn exp(self) -> Self {
        crate::math::exp_log::expd(self)
    }
    fn ln(self) -> Self {
        crate::math::exp_log::lnd(self)
    }
    fn sin(self) -> Self {
        crate::math::trig::sind(self)
    }
    fn cos(self) -> Self {
        crate::math::trig::cosd(self)
    }
    fn tanh(self) -> Self {
        crate::math::trig::tanhd(self)
    }
    fn relu(self) -> Self {
        self.max(0.0)
    }
    fn sigmoid(self) -> Self {
        1.0 / (1.0 + (-self).exp())
    }
    fn powf(self, n: Self) -> Self {
        crate::math::power::powd(self, n)
    }
    fn round(self) -> Self {
        crate::math::rounding::roundd(self)
    }
    fn recip(self) -> Self {
        1.0 / self
    }
    fn from_usize(n: usize) -> Self {
        n as f64
    }
    fn from_f64(x: f64) -> Self {
        x
    }
    fn from_f32(x: f32) -> Self {
        x as f64
    }

    fn layout() -> Layout {
        Layout::new(11, 52, 1023, true, 0x7ff_fffffffffffff)
    }
    fn dtype() -> DType {
        DType::F64
    }
    fn to_f64_word(self) -> u64 {
        self.to_bits()
    }
    fn from_f64_word(word: u64) -> Self {
        Self::from_bits(word)
    }
    fn write_le_bytes(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }
    fn from_le_bytes(bytes: &[u8]) -> Self {
        f64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])
    }
}

impl Float for F32 {
    const ZERO: Self = Self::from_bits(0x0000_0000);
    const ONE: Self = Self::from_bits(0x3f80_0000);
    const HALF: Self = Self::from_bits(0x3f00_0000);
    const TWO: Self = Self::from_bits(0x4000_0000);
    const NEG_INF: Self = Self::from_bits(0xff80_0000);
    const POS_INF: Self = Self::from_bits(0x7f80_0000);
    const EPSILON: Self = Self::from_bits(0x3400_0000);

    #[inline]
    fn abs(self) -> Self {
        Self::from_bits(self.0 & 0x7fff_ffff)
    }
    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self.to_native())
    }
    #[inline]
    fn is_nan(self) -> bool {
        f32::is_nan(self.to_native())
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        if self > other {
            self
        } else {
            other
        }
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        if self < other {
            self
        } else {
            other
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        Self::from_native(sqrtf(self.to_native()))
    }
    #[inline]
    fn exp(self) -> Self {
        Self::from_native(expf(self.to_native()))
    }
    #[inline]
    fn ln(self) -> Self {
        Self::from_native(lnf(self.to_native()))
    }
    #[inline]
    fn sin(self) -> Self {
        Self::from_native(sinf(self.to_native()))
    }
    #[inline]
    fn cos(self) -> Self {
        Self::from_native(cosf(self.to_native()))
    }
    #[inline]
    fn tanh(self) -> Self {
        Self::from_native(tanhf(self.to_native()))
    }
    #[inline]
    fn relu(self) -> Self {
        self.max(Self::ZERO)
    }
    #[inline]
    fn sigmoid(self) -> Self {
        Self::from_native(sigmoidf(self.to_native()))
    }
    #[inline]
    fn powf(self, other: Self) -> Self {
        Self::from_native(powf(self.to_native(), other.to_native()))
    }
    #[inline]
    fn round(self) -> Self {
        Self::from_native(roundf(self.to_native()))
    }
    #[inline]
    fn recip(self) -> Self {
        Self::from_native(1.0 / self.to_native())
    }
    fn from_usize(n: usize) -> Self {
        Self::from_native(n as f32)
    }
    fn from_f64(x: f64) -> Self {
        Self::from_native(x as f32)
    }
    fn from_f32(x: f32) -> Self {
        Self::from_native(x)
    }

    const BYTE_SIZE: usize = 4;
    const DTYPE_TAG: u8 = 0;
    #[inline]
    fn layout() -> Layout {
        DType::F32.layout()
    }
    #[inline]
    fn dtype() -> DType {
        DType::F32
    }
    #[inline]
    fn to_f64_word(self) -> u64 {
        self.0 as u64
    }
    #[inline]
    fn from_f64_word(word: u64) -> Self {
        Self::from_bits(word as u32)
    }
    #[inline]
    fn write_le_bytes(self, out: &mut [u8]) {
        out[..4].copy_from_slice(&self.0.to_le_bytes());
    }
    #[inline]
    fn from_le_bytes(bytes: &[u8]) -> Self {
        Self::from_bits(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

impl core::ops::Add for F32 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::from_native(self.to_native() + rhs.to_native())
    }
}

impl core::ops::Sub for F32 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::from_native(self.to_native() - rhs.to_native())
    }
}

impl core::ops::Mul for F32 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::from_native(self.to_native() * rhs.to_native())
    }
}

impl core::ops::Div for F32 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self::from_native(self.to_native() / rhs.to_native())
    }
}

impl core::ops::Neg for F32 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::from_native(-self.to_native())
    }
}

impl core::ops::AddAssign for F32 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl core::ops::SubAssign for F32 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl core::ops::MulAssign for F32 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl core::ops::DivAssign for F32 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl PartialEq for F32 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(core::cmp::Ordering::Equal)
    }
}

impl PartialOrd for F32 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.to_native().partial_cmp(&other.to_native())
    }
}

impl Float for F64 {
    const ZERO: Self = Self::from_bits(0x0000_0000_0000_0000);
    const ONE: Self = Self::from_bits(0x3ff0_0000_0000_0000);
    const HALF: Self = Self::from_bits(0x3fe0_0000_0000_0000);
    const TWO: Self = Self::from_bits(0x4000_0000_0000_0000);
    const NEG_INF: Self = Self::from_bits(0xfff0_0000_0000_0000);
    const POS_INF: Self = Self::from_bits(0x7ff0_0000_0000_0000);
    const EPSILON: Self = Self::from_bits(0x3cb0_0000_0000_0000);

    #[inline]
    fn abs(self) -> Self {
        Self::from_bits(self.0 & 0x7fff_ffff_ffff_ffff)
    }
    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self.to_native())
    }
    #[inline]
    fn is_nan(self) -> bool {
        f64::is_nan(self.to_native())
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        if self > other {
            self
        } else {
            other
        }
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        if self < other {
            self
        } else {
            other
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        Self::from_native(sqrtd(self.to_native()))
    }
    #[inline]
    fn exp(self) -> Self {
        Self::from_native(expd(self.to_native()))
    }
    #[inline]
    fn ln(self) -> Self {
        Self::from_native(lnd(self.to_native()))
    }
    #[inline]
    fn sin(self) -> Self {
        Self::from_native(sind(self.to_native()))
    }
    #[inline]
    fn cos(self) -> Self {
        Self::from_native(cosd(self.to_native()))
    }
    #[inline]
    fn tanh(self) -> Self {
        Self::from_native(tanhd(self.to_native()))
    }
    #[inline]
    fn relu(self) -> Self {
        self.max(Self::ZERO)
    }
    #[inline]
    fn sigmoid(self) -> Self {
        Self::from_native(sigmoidd(self.to_native()))
    }
    #[inline]
    fn powf(self, other: Self) -> Self {
        Self::from_native(powd(self.to_native(), other.to_native()))
    }
    #[inline]
    fn round(self) -> Self {
        Self::from_native(roundd(self.to_native()))
    }
    #[inline]
    fn recip(self) -> Self {
        Self::from_native(1.0 / self.to_native())
    }
    fn from_usize(n: usize) -> Self {
        Self::from_native(n as f64)
    }
    fn from_f64(x: f64) -> Self {
        Self::from_native(x)
    }
    fn from_f32(x: f32) -> Self {
        Self::from_native(x as f64)
    }

    const BYTE_SIZE: usize = 8;
    const DTYPE_TAG: u8 = 1;
    #[inline]
    fn layout() -> Layout {
        DType::F64.layout()
    }
    #[inline]
    fn dtype() -> DType {
        DType::F64
    }
    #[inline]
    fn to_f64_word(self) -> u64 {
        self.0
    }
    #[inline]
    fn from_f64_word(word: u64) -> Self {
        Self::from_bits(word)
    }
    #[inline]
    fn write_le_bytes(self, out: &mut [u8]) {
        out[..8].copy_from_slice(&self.0.to_le_bytes());
    }
    #[inline]
    fn from_le_bytes(bytes: &[u8]) -> Self {
        Self::from_bits(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }
}

impl core::ops::Add for F64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::from_native(self.to_native() + rhs.to_native())
    }
}

impl core::ops::Sub for F64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::from_native(self.to_native() - rhs.to_native())
    }
}

impl core::ops::Mul for F64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::from_native(self.to_native() * rhs.to_native())
    }
}

impl core::ops::Div for F64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self::from_native(self.to_native() / rhs.to_native())
    }
}

impl core::ops::Neg for F64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::from_native(-self.to_native())
    }
}

impl core::ops::AddAssign for F64 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl core::ops::SubAssign for F64 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl core::ops::MulAssign for F64 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl core::ops::DivAssign for F64 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl PartialEq for F64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(core::cmp::Ordering::Equal)
    }
}

impl PartialOrd for F64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.to_native().partial_cmp(&other.to_native())
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct F16(u16);

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct BF16(u16);

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct TF32(u32);

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct E4M3(u8);

#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct E5M2(u8);

impl F16 {
    pub(crate) const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
    pub const fn to_bits(self) -> u16 {
        self.0
    }
}

impl BF16 {
    pub(crate) const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
    pub const fn to_bits(self) -> u16 {
        self.0
    }
}

impl TF32 {
    pub(crate) const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }
    pub const fn to_bits(self) -> u32 {
        self.0
    }
}

impl E4M3 {
    pub(crate) const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }
    pub const fn to_bits(self) -> u8 {
        self.0
    }
}

impl E5M2 {
    pub(crate) const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }
    pub const fn to_bits(self) -> u8 {
        self.0
    }
}

#[inline]
fn flip_sign(word: u64, sign_mask: u64) -> u64 {
    word ^ sign_mask
}

fn fp_add_bits(left: u64, right: u64, layout: Layout) -> u64 {
    let Layout {
        fraction_bits,
        bias,
        has_infinity,
        ..
    } = layout;
    let sign_mask = layout.sign_mask();
    let exponent_mask = layout.exponent_mask();
    let fraction_mask = layout.fraction_mask();
    let max_exponent = layout.max_exponent() as i32;
    let mut left_exp = ((left & exponent_mask) >> fraction_bits) as i32;
    let mut right_exp = ((right & exponent_mask) >> fraction_bits) as i32;
    let left_sign = layout.is_negative(left);
    let right_sign = layout.is_negative(right);
    let mut left_mantissa = (left & fraction_mask) as i64;
    let mut right_mantissa = (right & fraction_mask) as i64;
    if layout.is_nan_word(left) {
        return left;
    }

    if layout.is_nan_word(right) {
        return right;
    }

    if has_infinity && (left_exp == max_exponent || right_exp == max_exponent) {
        return if left_exp == max_exponent {
            left
        } else {
            right
        };
    }

    if left_exp == 0 {
        left_exp = 1;
    } else {
        left_mantissa |= 1i64 << fraction_bits;
    }
    if right_exp == 0 {
        right_exp = 1;
    } else {
        right_mantissa |= 1i64 << fraction_bits;
    }
    let left_unbiased_exp = left_exp - bias;
    let right_unbiased_exp = right_exp - bias;
    let common_exp = left_unbiased_exp.max(right_unbiased_exp);
    left_mantissa <<= 3;
    right_mantissa <<= 3;
    if common_exp > left_unbiased_exp {
        left_mantissa >>= (common_exp - left_unbiased_exp).min(62) as u32;
    }
    if common_exp > right_unbiased_exp {
        right_mantissa >>= (common_exp - right_unbiased_exp).min(62) as u32;
    }
    let (sign, mut mantissa) = if left_sign == right_sign {
        (left_sign, left_mantissa + right_mantissa)
    } else if left_mantissa >= right_mantissa {
        (left_sign, left_mantissa - right_mantissa)
    } else {
        (right_sign, right_mantissa - left_mantissa)
    };
    if mantissa == 0 {
        return 0;
    }
    let target = fraction_bits + 3;
    let mut exponent = common_exp + bias;
    while mantissa >= (1i64 << (target + 1)) {
        mantissa = (mantissa + 1) >> 1;
        exponent += 1;
    }
    while mantissa < (1i64 << target) && exponent > 1 {
        mantissa <<= 1;
        exponent -= 1;
    }
    if exponent >= max_exponent {
        return layout.overflow_word(sign);
    }
    let fraction = if exponent == 1 && mantissa < (1i64 << fraction_bits) {
        mantissa >> 3
    } else {
        (mantissa >> 3) & fraction_mask as i64
    } as u64;
    (if sign { sign_mask } else { 0 }) | ((exponent as u64) << fraction_bits) | fraction
}

fn fp_mul_bits(left: u64, right: u64, layout: Layout) -> u64 {
    let Layout {
        fraction_bits,
        bias,
        ..
    } = layout;
    let sign_mask = layout.sign_mask();
    let exponent_mask = layout.exponent_mask();
    let fraction_mask = layout.fraction_mask();
    let max_exponent = layout.max_exponent();
    let negative = layout.is_negative(left) != layout.is_negative(right);
    let left_exp = (left & exponent_mask) >> fraction_bits;
    let right_exp = (right & exponent_mask) >> fraction_bits;
    let left_fraction = left & fraction_mask;
    let right_fraction = right & fraction_mask;
    if layout.is_nan_word(left) || layout.is_nan_word(right) {
        return layout.nan_word();
    }
    if layout.has_infinity && (left_exp == max_exponent || right_exp == max_exponent) {
        return layout.overflow_word(negative);
    }
    if (left_exp == 0 && left_fraction == 0) || (right_exp == 0 && right_fraction == 0) {
        return if negative { sign_mask } else { 0 };
    }
    let left_mantissa = if left_exp == 0 {
        left_fraction
    } else {
        (1 << fraction_bits) | left_fraction
    };
    let right_mantissa = if right_exp == 0 {
        right_fraction
    } else {
        (1 << fraction_bits) | right_fraction
    };
    let mut exponent = left_exp as i32 + right_exp as i32 - bias;
    let product = left_mantissa * right_mantissa;
    let mut mantissa = product >> fraction_bits;
    let remainder = product & fraction_mask;
    let half = 1u64 << (fraction_bits - 1);
    if remainder > half || (remainder == half && mantissa & 1 == 1) {
        mantissa += 1;
    }
    if mantissa >= (1 << (fraction_bits + 1)) {
        mantissa >>= 1;
        exponent += 1;
    }
    if exponent <= 0 {
        return if negative { sign_mask } else { 0 };
    }
    if exponent >= max_exponent as i32 {
        return layout.overflow_word(negative);
    }
    (if negative { sign_mask } else { 0 })
        | ((exponent as u64) << fraction_bits)
        | (mantissa & fraction_mask)
}

fn fp_div_bits(left: u64, right: u64, layout: Layout) -> u64 {
    let Layout {
        fraction_bits,
        bias,
        ..
    } = layout;
    let sign_mask = layout.sign_mask();
    let exponent_mask = layout.exponent_mask();
    let fraction_mask = layout.fraction_mask();
    let max_exponent = layout.max_exponent();
    let negative = layout.is_negative(left) != layout.is_negative(right);
    let left_exp = (left & exponent_mask) >> fraction_bits;
    let right_exp = (right & exponent_mask) >> fraction_bits;
    let left_fraction = left & fraction_mask;
    let right_fraction = right & fraction_mask;
    if layout.is_nan_word(left) || layout.is_nan_word(right) {
        return layout.nan_word();
    }
    if right_exp == 0 && right_fraction == 0 {
        return layout.overflow_word(negative);
    }
    if left_exp == 0 && left_fraction == 0 {
        return if negative { sign_mask } else { 0 };
    }
    let left_mantissa = if left_exp == 0 {
        left_fraction
    } else {
        (1 << fraction_bits) | left_fraction
    };
    let right_mantissa = if right_exp == 0 {
        right_fraction
    } else {
        (1 << fraction_bits) | right_fraction
    };
    let mut exponent = left_exp as i32 - right_exp as i32 + bias;
    let mut quotient = (left_mantissa << (fraction_bits + 3)) / right_mantissa;
    while quotient >= (1 << (fraction_bits + 4)) {
        quotient >>= 1;
        exponent += 1;
    }
    while quotient < (1 << (fraction_bits + 3)) && exponent > 1 {
        quotient <<= 1;
        exponent -= 1;
    }
    if exponent <= 0 {
        return if negative { sign_mask } else { 0 };
    }
    if exponent >= max_exponent as i32 {
        return layout.overflow_word(negative);
    }
    (if negative { sign_mask } else { 0 })
        | ((exponent as u64) << fraction_bits)
        | ((quotient >> 3) & fraction_mask)
}

macro_rules! impl_float_bits {
    ($type:ty, $storage:ty, $byte_size:expr, $dtype:expr,
     $zero:expr, $one:expr, $half:expr, $two:expr,
     $neg_inf:expr, $pos_inf:expr, $epsilon:expr, $dtype_tag:expr,
     $exponent_bits:expr, $fraction_bits:expr, $bias:expr) => {
        impl PartialEq for $type {
            fn eq(&self, other: &Self) -> bool {
                self.partial_cmp(other) == Some(core::cmp::Ordering::Equal)
            }
        }
        impl PartialOrd for $type {
            fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
                use core::cmp::Ordering;
                let layout = <$type as Float>::layout();
                let magnitude_mask = layout.magnitude_mask();
                let left = layout.pack(self.to_bits() as u64);
                let right = layout.pack(other.to_bits() as u64);
                if <Self as Float>::is_nan(*self) || <Self as Float>::is_nan(*other) {
                    return None;
                }
                let left_magnitude = left & magnitude_mask;
                let right_magnitude = right & magnitude_mask;
                if left_magnitude == 0 && right_magnitude == 0 {
                    return Some(Ordering::Equal);
                }
                let left_negative = layout.is_negative(left);
                let right_negative = layout.is_negative(right);
                match (left_negative, right_negative) {
                    (false, true) => Some(Ordering::Greater),
                    (true, false) => Some(Ordering::Less),
                    (false, false) => left_magnitude.partial_cmp(&right_magnitude),
                    (true, true) => right_magnitude.partial_cmp(&left_magnitude),
                }
            }
        }
        impl core::ops::Add for $type {
            type Output = Self;
            fn add(self, rhs: Self) -> Self {
                let layout = <$type as Float>::layout();
                Self::from_bits(layout.unpack(fp_add_bits(
                    layout.pack(self.to_bits() as u64),
                    layout.pack(rhs.to_bits() as u64),
                    layout,
                )) as _)
            }
        }
        impl core::ops::Sub for $type {
            type Output = Self;
            fn sub(self, rhs: Self) -> Self {
                let layout = <$type as Float>::layout();
                let flipped = flip_sign(layout.pack(rhs.to_bits() as u64), layout.sign_mask());
                Self::from_bits(layout.unpack(fp_add_bits(
                    layout.pack(self.to_bits() as u64),
                    flipped,
                    layout,
                )) as _)
            }
        }
        impl core::ops::Mul for $type {
            type Output = Self;
            fn mul(self, rhs: Self) -> Self {
                let layout = <$type as Float>::layout();
                Self::from_bits(layout.unpack(fp_mul_bits(
                    layout.pack(self.to_bits() as u64),
                    layout.pack(rhs.to_bits() as u64),
                    layout,
                )) as _)
            }
        }
        impl core::ops::Div for $type {
            type Output = Self;
            fn div(self, rhs: Self) -> Self {
                let layout = <$type as Float>::layout();
                Self::from_bits(layout.unpack(fp_div_bits(
                    layout.pack(self.to_bits() as u64),
                    layout.pack(rhs.to_bits() as u64),
                    layout,
                )) as _)
            }
        }
        impl core::ops::Neg for $type {
            type Output = Self;
            fn neg(self) -> Self {
                let layout = <$type as Float>::layout();
                Self::from_bits(((self.to_bits() as u64) ^ layout.storage_sign_mask()) as _)
            }
        }
        impl core::ops::AddAssign for $type {
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }
        impl core::ops::SubAssign for $type {
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }
        impl core::ops::MulAssign for $type {
            fn mul_assign(&mut self, rhs: Self) {
                *self = *self * rhs;
            }
        }
        impl core::ops::DivAssign for $type {
            fn div_assign(&mut self, rhs: Self) {
                *self = *self / rhs;
            }
        }
        impl $type {
            const fn exact(n: u32) -> $type {
                if n == 0 {
                    return <$type>::from_bits($zero);
                }
                let mut leading = 0u32;
                while (n >> (leading + 1)) != 0 {
                    leading += 1;
                }
                let fraction_bits = $fraction_bits as u32;
                let shift = fraction_bits.saturating_sub(leading);
                let fraction = (n << shift) & ((1u32 << fraction_bits) - 1);
                let biased = leading as i32 + $bias as i32;
                if biased >= (1 << $exponent_bits) - 1 {
                    return <$type>::from_bits($pos_inf);
                }
                let layout = $dtype.layout();
                <$type>::from_bits(
                    layout.unpack(((biased as u32) << fraction_bits | fraction) as u64) as _,
                )
            }
        }

        impl Float for $type {
            const ZERO: Self = Self::from_bits($zero);
            const ONE: Self = Self::from_bits($one);
            const HALF: Self = Self::from_bits($half);
            const TWO: Self = Self::from_bits($two);
            const NEG_INF: Self = Self::from_bits($neg_inf);
            const POS_INF: Self = Self::from_bits($pos_inf);
            const EPSILON: Self = Self::from_bits($epsilon);
            fn abs(self) -> Self {
                let layout = <$type as Float>::layout();
                Self::from_bits(((self.to_bits() as u64) & !layout.storage_sign_mask()) as _)
            }
            fn is_finite(self) -> bool {
                let layout = <$type as Float>::layout();
                layout.is_finite_word(layout.pack(self.to_bits() as u64))
            }
            fn is_nan(self) -> bool {
                let layout = <$type as Float>::layout();
                layout.is_nan_word(layout.pack(self.to_bits() as u64))
            }
            fn max(self, other: Self) -> Self {
                let layout = <$type as Float>::layout();
                let left = layout.pack(self.to_bits() as u64);
                let right = layout.pack(other.to_bits() as u64);
                let self_abs = left & layout.magnitude_mask();
                let other_abs = right & layout.magnitude_mask();
                if layout.is_nan_word(left) {
                    return other;
                }
                if layout.is_nan_word(right) {
                    return self;
                }
                if layout.is_negative(left) {
                    if !layout.is_negative(right) {
                        other
                    } else if self_abs < other_abs {
                        other
                    } else {
                        self
                    }
                } else if layout.is_negative(right) {
                    self
                } else if self_abs > other_abs {
                    self
                } else {
                    other
                }
            }
            fn min(self, other: Self) -> Self {
                let layout = <$type as Float>::layout();
                let left = layout.pack(self.to_bits() as u64);
                let right = layout.pack(other.to_bits() as u64);
                let self_abs = left & layout.magnitude_mask();
                let other_abs = right & layout.magnitude_mask();
                if layout.is_nan_word(left) {
                    return other;
                }
                if layout.is_nan_word(right) {
                    return self;
                }
                if layout.is_negative(left) {
                    if !layout.is_negative(right) {
                        self
                    } else if self_abs > other_abs {
                        self
                    } else {
                        other
                    }
                } else if layout.is_negative(right) {
                    other
                } else if self_abs < other_abs {
                    self
                } else {
                    other
                }
            }
            fn sqrt(self) -> Self {
                if self <= Self::ZERO {
                    return Self::ZERO;
                }
                let mut estimate = if self > Self::ONE { self } else { Self::ONE };
                for _ in 0..8 {
                    estimate = (estimate + self / estimate) / Self::TWO;
                }
                estimate
            }
            fn exp(self) -> Self {
                let mut term = Self::ONE;
                let mut sum = Self::ONE;
                for index in 1..16 {
                    term = term * self / Self::exact(index as u32);
                    sum += term;
                }
                sum
            }
            fn ln(self) -> Self {
                if self <= Self::ZERO {
                    return Self::NEG_INF;
                }
                let y = (self - Self::ONE) / (self + Self::ONE);
                let y2 = y * y;
                let mut power = y;
                let mut sum = y;
                for index in 1..8 {
                    power *= y2;
                    sum += power / Self::exact((2 * index + 1) as u32);
                }
                Self::TWO * sum
            }
            fn sin(self) -> Self {
                let x2 = self * self;
                let mut term = self;
                let mut sum = self;
                for index in 1..6 {
                    let denominator = Self::exact(((2 * index) * (2 * index + 1)) as u32);
                    term = -term * x2 / denominator;
                    sum += term;
                }
                sum
            }
            fn cos(self) -> Self {
                let x2 = self * self;
                let mut term = Self::ONE;
                let mut sum = Self::ONE;
                for index in 1..6 {
                    let denominator = Self::exact(((2 * index - 1) * (2 * index)) as u32);
                    term = -term * x2 / denominator;
                    sum += term;
                }
                sum
            }
            fn tanh(self) -> Self {
                let e = (Self::TWO * self.abs()).exp();
                let t = if e.is_finite() {
                    (e - Self::ONE) / (e + Self::ONE)
                } else {
                    Self::ONE
                };
                if self >= Self::ZERO {
                    t
                } else {
                    -t
                }
            }
            fn relu(self) -> Self {
                self.max(Self::ZERO)
            }
            fn sigmoid(self) -> Self {
                let e = self.abs().exp();
                if !e.is_finite() {
                    return if self >= Self::ZERO {
                        Self::ONE
                    } else {
                        Self::ZERO
                    };
                }
                if self >= Self::ZERO {
                    e / (e + Self::ONE)
                } else {
                    Self::ONE / (e + Self::ONE)
                }
            }
            fn powf(self, other: Self) -> Self {
                (other * self.ln()).exp()
            }
            fn round(self) -> Self {
                let layout = <$type as Float>::layout();
                let fraction_bits = layout.fraction_bits;
                let bits = layout.pack(self.to_bits() as u64);
                let exponent = ((bits >> fraction_bits) & layout.max_exponent()) as i32;
                if exponent == 0
                    || (layout.has_infinity && exponent == layout.max_exponent() as i32)
                {
                    return self;
                }
                let shift = fraction_bits as i32 + layout.bias - exponent;
                if shift <= 0 {
                    return self;
                }
                let half = 1u64 << (shift - 1);
                let dropped = bits & ((1u64 << shift) - 1);
                let mut result = bits & !((1u64 << shift) - 1);
                if dropped >= half {
                    result += 1u64 << shift;
                }
                if layout.has_infinity
                    && (result & layout.exponent_mask()) == layout.exponent_mask()
                {
                    return Self::from_bits(
                        layout.unpack((bits & layout.sign_mask()) | layout.exponent_mask()) as _,
                    );
                }
                if !layout.has_infinity && (result & layout.exponent_mask()) > layout.max_finite {
                    return Self::from_bits(
                        layout.unpack((bits & layout.sign_mask()) | layout.max_finite) as _,
                    );
                }
                Self::from_bits(layout.unpack(result) as _)
            }
            fn recip(self) -> Self {
                Self::ONE / self
            }
            const BYTE_SIZE: usize = $byte_size;
            const DTYPE_TAG: u8 = $dtype_tag;
            fn layout() -> Layout {
                $dtype.layout()
            }
            fn dtype() -> DType {
                $dtype
            }
            fn to_f64_word(self) -> u64 {
                <$type as Float>::layout().pack(self.to_bits() as u64)
            }
            fn from_f64_word(word: u64) -> Self {
                Self::from_bits(<$type as Float>::layout().unpack(word) as _)
            }
            fn write_le_bytes(self, out: &mut [u8]) {
                out[..$byte_size].copy_from_slice(&self.to_bits().to_le_bytes());
            }
            fn from_le_bytes(bytes: &[u8]) -> Self {
                let mut word: $storage = 0;
                for index in 0..$byte_size {
                    word |= (bytes[index] as $storage) << (8 * index);
                }
                Self::from_bits(word)
            }
            fn from_usize(n: usize) -> Self {
                Self::exact(n as u32)
            }
            fn from_f64(x: f64) -> Self {
                Self::exact(x as u32)
            }
            fn from_f32(x: f32) -> Self {
                Self::exact(x as u32)
            }
        }
    };
}

impl_float_bits!(
    F16,
    u16,
    2,
    DType::F16,
    0x0000,
    0x3c00,
    0x3800,
    0x4000,
    0xfc00,
    0x7c00,
    0x1400,
    2,
    5,
    10,
    15
);
impl_float_bits!(
    BF16,
    u16,
    2,
    DType::BF16,
    0x0000,
    0x3f80,
    0x3f00,
    0x4000,
    0xff80,
    0x7f80,
    0x3c00,
    3,
    8,
    7,
    127
);
impl_float_bits!(
    TF32,
    u32,
    4,
    DType::TF32,
    0x0000_0000,
    0x3f80_0000,
    0x3f00_0000,
    0x4000_0000,
    0xff80_0000,
    0x7f80_0000,
    0x3f80_2000,
    4,
    8,
    10,
    127
);
impl_float_bits!(
    E4M3,
    u8,
    1,
    DType::E4M3,
    0x00,
    0x38,
    0x30,
    0x40,
    0xfe,
    0x7e,
    0x20,
    5,
    4,
    3,
    7
);
impl_float_bits!(
    E5M2,
    u8,
    1,
    DType::E5M2,
    0x00,
    0x3c,
    0x38,
    0x40,
    0xfc,
    0x7c,
    0x34,
    6,
    5,
    2,
    15
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathError {
    Carve(CarveError),
    NonFinite,
}

impl From<CarveError> for MathError {
    fn from(error: CarveError) -> Self {
        MathError::Carve(error)
    }
}

pub(crate) fn carve_buffer<'a, T: Float>(carve: Carve<'a>) -> Result<Buf<'a, T>, MathError> {
    Buf::from_carve(carve).map_err(MathError::from)
}

pub(crate) fn carve_softmax_rows<T: Float>(
    buffer: &mut Buf<'_, T>,
    rows: usize,
) -> Result<usize, MathError> {
    let count = T::carve_count(buffer)?;

    if count == 0 {
        return Ok(0);
    }

    if rows == 0 || count % rows != 0 {
        return Err(CarveError::SizeMismatch.into());
    }

    let width = count / rows;

    for row in 0..rows {
        let start = row * width;
        let end = start + width;

        let mut peak = T::NEG_INF;

        for index in start..end {
            let value = T::carve_read(buffer, index)?;

            if value > peak {
                peak = value;
            }
        }

        let mut total = T::ZERO;

        for index in start..end {
            let value = T::carve_read(buffer, index)?;
            let exponent = (value - peak).exp();

            if !exponent.is_finite() {
                return Err(MathError::NonFinite);
            }

            total += exponent;
        }

        if !total.is_finite() || total <= T::ZERO {
            return Err(MathError::NonFinite);
        }

        let inverse = T::ONE / total;

        for index in start..end {
            let value = T::carve_read(buffer, index)?;
            let normalized = (value - peak).exp() * inverse;

            if !normalized.is_finite() {
                return Err(MathError::NonFinite);
            }

            T::carve_write(buffer, index, normalized)?;
        }
    }

    Ok(count)
}
