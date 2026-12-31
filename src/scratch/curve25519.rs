const MASK: u64 = (1 << 51) - 1;
const PRIME: [u64; 5] = [MASK - 18, MASK, MASK, MASK, MASK];

#[derive(Clone, Copy)]
pub(super) struct Field(pub [u64; 5]);
impl Field {
    pub const ZERO: Self = Self([0; 5]);
    pub const ONE: Self = Self([1, 0, 0, 0, 0]);
    fn reduce(mut limbs: [u128; 5]) -> Self {
        for _ in 0..3 {
            for i in 0..4 {
                limbs[i + 1] += limbs[i] >> 51;
                limbs[i] &= u128::from(MASK);
            }
            limbs[0] += 19 * (limbs[4] >> 51);
            limbs[4] &= u128::from(MASK);
        }
        Self(core::array::from_fn(|i| limbs[i] as u64))
    }
    pub fn add(self, rhs: Self) -> Self {
        Self::reduce(core::array::from_fn(|i| {
            u128::from(self.0[i]) + u128::from(rhs.0[i])
        }))
    }
    pub fn sub(self, rhs: Self) -> Self {
        Self::reduce(core::array::from_fn(|i| {
            u128::from(self.0[i] + 2 * PRIME[i] - rhs.0[i])
        }))
    }
    pub fn mul(self, rhs: Self) -> Self {
        let mut product = [0u128; 5];
        for i in 0..5 {
            for j in 0..5 {
                let position = i + j;
                let scale = if position < 5 { 1 } else { 19 };
                product[position % 5] += u128::from(self.0[i]) * u128::from(rhs.0[j]) * scale;
            }
        }
        Self::reduce(product)
    }
    pub fn square(self) -> Self {
        self.mul(self)
    }
    pub fn select(self, other: Self, bit: u8) -> Self {
        let mask = 0u64.wrapping_sub(u64::from(bit & 1));
        Self(core::array::from_fn(|i| {
            (self.0[i] & !mask) | (other.0[i] & mask)
        }))
    }
    pub fn pow(self, exponent: &[u8; 32]) -> Self {
        let mut value = Self::ONE;
        for bit in (0..256).rev() {
            value = value.square();
            value = value.select(value.mul(self), exponent[bit / 8] >> (bit % 8));
        }
        value
    }
    pub fn inverse(self) -> Self {
        let mut power = [0xff; 32];
        power[0] = 0xeb;
        power[31] = 0x7f;
        self.pow(&power)
    }
    pub fn encode(self) -> [u8; 32] {
        let limbs = Self::reduce(self.0.map(u128::from));
        let mut difference = [0; 5];
        let mut borrow = 0;
        for i in 0..5 {
            let d = limbs.0[i].wrapping_sub(PRIME[i] + borrow);
            difference[i] = d & MASK;
            borrow = d >> 63;
        }
        let canonical = limbs.select(Self(difference), (borrow ^ 1) as u8);
        let mut bytes = [0; 32];
        for bit in 0..255 {
            bytes[bit / 8] |= (((canonical.0[bit / 51] >> (bit % 51)) & 1) as u8) << (bit % 8);
        }
        bytes
    }
    pub fn from_low_255_bits(bytes: &[u8; 32]) -> Self {
        let mut limbs = [0; 5];
        for bit in 0..255 {
            limbs[bit / 51] |= u64::from((bytes[bit / 8] >> (bit % 8)) & 1) << (bit % 51);
        }
        Self(limbs)
    }
    pub fn decode(bytes: &[u8; 32]) -> Option<Self> {
        let value = Self::from_low_255_bits(bytes);
        (value.encode() == *bytes).then_some(value)
    }
    pub fn equals(self, rhs: Self) -> bool {
        self.encode() == rhs.encode()
    }
}
