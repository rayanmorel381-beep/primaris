pub(super) struct Scalar([u64; 4]);
impl Scalar {
    pub const ORDER: [u64; 4] = [
        0x5812631a5cf5d3ed,
        0x14def9dea2f79cd6,
        0,
        0x1000000000000000,
    ];
    fn select(&self, other: &Self, bit: u8) -> Self {
        let mask = 0u64.wrapping_sub(u64::from(bit & 1));
        Self(core::array::from_fn(|i| {
            (self.0[i] & !mask) | (other.0[i] & mask)
        }))
    }
    pub fn add(&self, rhs: &Self) -> Self {
        let mut sum = [0; 4];
        let mut carry = 0u128;
        for (i, limb) in sum.iter_mut().enumerate() {
            carry += u128::from(self.0[i]) + u128::from(rhs.0[i]);
            *limb = carry as u64;
            carry >>= 64;
        }
        let mut reduced = [0; 4];
        let mut borrow = false;
        for i in 0..4 {
            let (value, first) = sum[i].overflowing_sub(Self::ORDER[i]);
            let (value, second) = value.overflowing_sub(u64::from(borrow));
            reduced[i] = value;
            borrow = first | second;
        }
        Self(sum).select(&Self(reduced), u8::from(!borrow))
    }
    pub fn reduce(bytes: &[u8]) -> Self {
        let mut value = Self([0; 4]);
        for bit in (0..bytes.len() * 8).rev() {
            value = value.add(&value);
            let plus_one = value.add(&Self([1, 0, 0, 0]));
            value = value.select(&plus_one, bytes[bit / 8] >> (bit % 8));
        }
        value
    }
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut value = Self([0; 4]);
        for bit in (0..256).rev() {
            value = value.add(&value);
            let plus_self = value.add(self);
            value = value.select(&plus_self, (rhs.0[bit / 64] >> (bit % 64)) as u8);
        }
        value
    }
    pub fn encode(&self) -> [u8; 32] {
        let mut output = [0; 32];
        for (chunk, word) in output.as_chunks_mut::<8>().0.iter_mut().zip(self.0) {
            *chunk = word.to_le_bytes();
        }
        output
    }
    pub fn canonical(bytes: &[u8; 32]) -> bool {
        Self::reduce(bytes).encode() == *bytes
    }
    pub fn order_bytes() -> [u8; 32] {
        Self(Self::ORDER).encode()
    }
}
impl Drop for Scalar {
    fn drop(&mut self) {
        for word in &mut self.0 {
            unsafe { core::ptr::write_volatile(word, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}
