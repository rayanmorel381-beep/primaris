use super::hmac::HmacSha256;

pub struct HkdfSha256 {
    key: [u8; 32],
}
pub struct HkdfExpansion<I> {
    key: HkdfSha256,
    info: I,
    block: [u8; 32],
    counter: u16,
}
impl<I: AsRef<[u8]>> HkdfExpansion<I> {
    pub fn next_block(&mut self) -> Option<[u8; 32]> {
        if self.counter == 255 {
            return None;
        }
        let previous = if self.counter == 0 { 0 } else { 32 };
        self.counter += 1;
        self.block = HmacSha256::digest(
            &self.key.key,
            &[
                &self.block[..previous],
                self.info.as_ref(),
                &[self.counter as u8],
            ],
        );
        Some(self.block)
    }
}
impl<I> Drop for HkdfExpansion<I> {
    fn drop(&mut self) {
        for byte in &mut self.block {
            unsafe { core::ptr::write_volatile(byte, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}
impl HkdfSha256 {
    pub const MAX_OUTPUT_BYTES: usize = 255 * 32;

    pub fn extract(salt: &[u8], input: &[u8]) -> Self {
        Self {
            key: HmacSha256::digest(salt, &[input]),
        }
    }
    pub fn expansion<I: AsRef<[u8]>>(&self, info: I) -> HkdfExpansion<I> {
        HkdfExpansion {
            key: HkdfSha256 { key: self.key },
            info,
            block: [0; 32],
            counter: 0,
        }
    }
    pub fn expand(&self, info: &[u8], output: &mut [u8]) -> bool {
        if output.len() > Self::MAX_OUTPUT_BYTES {
            return false;
        }
        let mut expansion = self.expansion(info);
        for chunk in output.chunks_mut(32) {
            let mut block = expansion.next_block().unwrap();
            chunk.copy_from_slice(&block[..chunk.len()]);
            for byte in &mut block {
                unsafe { core::ptr::write_volatile(byte, 0) };
            }
        }
        true
    }
}
impl Drop for HkdfSha256 {
    fn drop(&mut self) {
        for byte in &mut self.key {
            unsafe { core::ptr::write_volatile(byte, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc5869_vectors_and_output_limit() {
        let input = [0x0b; 22];
        let salt: [u8; 13] = core::array::from_fn(|i| i as u8);
        let info: [u8; 10] = core::array::from_fn(|i| 0xf0 + i as u8);
        let hkdf = HkdfSha256::extract(&salt, &input);
        let mut output = [0; 42];
        assert!(hkdf.expand(&info, &mut output));
        assert_eq!(
            output,
            [
                0x3c, 0xb2, 0x5f, 0x25, 0xfa, 0xac, 0xd5, 0x7a, 0x90, 0x43, 0x4f, 0x64, 0xd0, 0x36,
                0x2f, 0x2a, 0x2d, 0x2d, 0x0a, 0x90, 0xcf, 0x1a, 0x5a, 0x4c, 0x5d, 0xb0, 0x2d, 0x56,
                0xec, 0xc4, 0xc5, 0xbf, 0x34, 0x00, 0x72, 0x08, 0xd5, 0xb8, 0x87, 0x18, 0x58, 0x65
            ]
        );
        assert!(HkdfSha256::extract(&[], &input).expand(&[], &mut output));
        assert_eq!(
            output,
            [
                0x8d, 0xa4, 0xe7, 0x75, 0xa5, 0x63, 0xc1, 0x8f, 0x71, 0x5f, 0x80, 0x2a, 0x06, 0x3c,
                0x5a, 0x31, 0xb8, 0xa1, 0x1f, 0x5c, 0x5e, 0xe1, 0x87, 0x9e, 0xc3, 0x45, 0x4e, 0x5f,
                0x3c, 0x73, 0x8d, 0x2d, 0x9d, 0x20, 0x13, 0x95, 0xfa, 0xa4, 0xb6, 0x1a, 0x96, 0xc8
            ]
        );
        let mut boundary = [0x5a; HkdfSha256::MAX_OUTPUT_BYTES + 1];
        assert!(!hkdf.expand(&info, &mut boundary));
        assert_eq!(boundary, [0x5a; HkdfSha256::MAX_OUTPUT_BYTES + 1]);
        assert!(hkdf.expand(&info, &mut boundary[..HkdfSha256::MAX_OUTPUT_BYTES]));
        assert_eq!(&boundary[..42], &{
            let mut expected = [0; 42];
            assert!(hkdf.expand(&info, &mut expected));
            expected
        });
        assert!(hkdf.expand(&[], &mut []));
    }
}
