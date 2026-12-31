use super::aes::Aes256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcmError {
    Length,
    Authentication,
}
pub struct Aes256Gcm {
    cipher: Aes256,
    hash_key: u128,
}
pub struct GcmAuthenticator {
    hash_key: u128,
    state: u128,
    mask: u128,
    block: [u8; 16],
    used: usize,
    aad_bytes: u64,
    data_bytes: u64,
    data_started: bool,
}
impl GcmAuthenticator {
    fn block(&mut self) {
        self.state = multiply(self.state ^ u128::from_be_bytes(self.block), self.hash_key);
        self.block.fill(0);
        self.used = 0;
    }
    fn update(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let count = (16 - self.used).min(bytes.len());
            self.block[self.used..self.used + count].copy_from_slice(&bytes[..count]);
            self.used += count;
            bytes = &bytes[count..];
            if self.used == 16 {
                self.block();
            }
        }
    }
    pub fn aad(&mut self, bytes: &[u8]) -> Result<(), GcmError> {
        if self.data_started {
            return Err(GcmError::Length);
        }
        let length = self
            .aad_bytes
            .checked_add(bytes.len() as u64)
            .filter(|&value| value <= u64::MAX / 8)
            .ok_or(GcmError::Length)?;
        self.update(bytes);
        self.aad_bytes = length;
        Ok(())
    }
    pub fn ciphertext(&mut self, bytes: &[u8]) -> Result<(), GcmError> {
        let length = self
            .data_bytes
            .checked_add(bytes.len() as u64)
            .filter(|&value| value <= Aes256Gcm::MAX_BYTES)
            .ok_or(GcmError::Length)?;
        if !self.data_started {
            if self.used != 0 {
                self.block();
            }
            self.data_started = true;
        }
        self.update(bytes);
        self.data_bytes = length;
        Ok(())
    }
    pub fn finish(mut self) -> [u8; 16] {
        if self.used != 0 {
            self.block();
        }
        let lengths = ((u128::from(self.aad_bytes) * 8) << 64) | (u128::from(self.data_bytes) * 8);
        (multiply(self.state ^ lengths, self.hash_key) ^ self.mask).to_be_bytes()
    }
}
impl Drop for GcmAuthenticator {
    fn drop(&mut self) {
        unsafe {
            core::ptr::write_volatile(&mut self.hash_key, 0);
            core::ptr::write_volatile(&mut self.state, 0);
            core::ptr::write_volatile(&mut self.mask, 0);
            core::ptr::write_volatile(&mut self.block, [0; 16]);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}
fn multiply(mut value: u128, mut factor: u128) -> u128 {
    let mut result = 0;
    for _ in 0..128 {
        result ^= factor & 0u128.wrapping_sub(value >> 127);
        factor =
            (factor >> 1) ^ (0xe1000000000000000000000000000000 & 0u128.wrapping_sub(factor & 1));
        value <<= 1;
    }
    result
}
impl Aes256Gcm {
    pub const MAX_BYTES: u64 = (u32::MAX as u64 - 1) * 16;
    pub fn new(key: &[u8; 32]) -> Self {
        let cipher = Aes256::new(key);
        let mut zero = [0; 16];
        cipher.crypt(&mut zero, false);
        Self {
            cipher,
            hash_key: u128::from_be_bytes(zero),
        }
    }
    fn validate(bytes: usize, aad: usize) -> Result<(), GcmError> {
        if bytes as u64 > Self::MAX_BYTES || (aad as u64).checked_mul(8).is_none() {
            return Err(GcmError::Length);
        }
        Ok(())
    }
    pub fn authenticator(&self, iv: &[u8; 12]) -> GcmAuthenticator {
        let mut mask = [0; 16];
        mask[..12].copy_from_slice(iv);
        mask[15] = 1;
        self.cipher.crypt(&mut mask, false);
        GcmAuthenticator {
            hash_key: self.hash_key,
            state: 0,
            mask: u128::from_be_bytes(mask),
            block: [0; 16],
            used: 0,
            aad_bytes: 0,
            data_bytes: 0,
            data_started: false,
        }
    }
    fn authenticate(&self, iv: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
        let mut authentication = self.authenticator(iv);
        authentication
            .aad(aad)
            .expect("validated associated data length");
        authentication
            .ciphertext(ciphertext)
            .expect("validated ciphertext length");
        authentication.finish()
    }
    pub fn transform_at(
        &self,
        iv: &[u8; 12],
        mut offset: u64,
        mut bytes: &mut [u8],
    ) -> Result<(), GcmError> {
        offset
            .checked_add(bytes.len() as u64)
            .filter(|&end| end <= Self::MAX_BYTES)
            .ok_or(GcmError::Length)?;
        while !bytes.is_empty() {
            let skip = (offset % 16) as usize;
            let count = (16 - skip).min(bytes.len());
            let mut counter = [0; 16];
            counter[..12].copy_from_slice(iv);
            counter[12..].copy_from_slice(&((offset / 16) as u32 + 2).to_be_bytes());
            self.cipher.crypt(&mut counter, false);
            for (byte, mask) in bytes[..count].iter_mut().zip(&counter[skip..]) {
                *byte ^= mask;
            }
            offset += count as u64;
            bytes = &mut bytes[count..];
        }
        Ok(())
    }
    pub fn seal(&self, iv: &[u8; 12], aad: &[u8], bytes: &mut [u8]) -> Result<[u8; 16], GcmError> {
        Self::validate(bytes.len(), aad.len())?;
        self.transform_at(iv, 0, bytes)?;
        Ok(self.authenticate(iv, aad, bytes))
    }
    pub fn open(
        &self,
        iv: &[u8; 12],
        aad: &[u8],
        bytes: &mut [u8],
        tag: &[u8; 16],
    ) -> Result<(), GcmError> {
        Self::validate(bytes.len(), aad.len())?;
        let expected = self.authenticate(iv, aad, bytes);
        let difference = expected
            .iter()
            .zip(tag)
            .fold(0u8, |sum, (a, b)| sum | (a ^ b));
        if difference != 0 {
            return Err(GcmError::Authentication);
        }
        self.transform_at(iv, 0, bytes)
    }
}
impl Drop for Aes256Gcm {
    fn drop(&mut self) {
        unsafe { core::ptr::write_volatile(&mut self.hash_key, 0) };
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hex<const N: usize>(text: &str) -> [u8; N] {
        core::array::from_fn(|i| u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).unwrap())
    }
    #[test]
    fn nist_aes256_gcm_partial_blocks_and_authentication_before_release() {
        let key = hex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308");
        let iv = hex("cafebabefacedbaddecaf888");
        let aad = hex::<20>("3ad77bb40d7a3660a89ecaf32466ef97f5d3d585");
        let plaintext=hex::<60>("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39");
        let ciphertext=hex::<60>("522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662");
        let tag = hex("e097195f4532da895fb917a5a55c6aa0");
        let engine = Aes256Gcm::new(&key);
        let mut bytes = plaintext;
        assert_eq!(engine.seal(&iv, &aad, &mut bytes), Ok(tag));
        assert_eq!(bytes, ciphertext);
        for index in 0..tag.len() {
            let mut changed = tag;
            changed[index] ^= 1;
            assert_eq!(
                engine.open(&iv, &aad, &mut bytes, &changed),
                Err(GcmError::Authentication)
            );
            assert_eq!(bytes, ciphertext);
        }
        let mut changed_aad = aad;
        changed_aad[0] ^= 1;
        assert_eq!(
            engine.open(&iv, &changed_aad, &mut bytes, &tag),
            Err(GcmError::Authentication)
        );
        assert_eq!(bytes, ciphertext);
        engine.open(&iv, &aad, &mut bytes, &tag).unwrap();
        assert_eq!(bytes, plaintext);
        for chunk in 1..=31 {
            let mut bytes = plaintext;
            let mut authentication = engine.authenticator(&iv);
            for block in aad.chunks(chunk) {
                authentication.aad(block).unwrap();
            }
            for (index, block) in bytes.chunks_mut(chunk).enumerate() {
                engine
                    .transform_at(&iv, (index * chunk) as u64, block)
                    .unwrap();
                authentication.ciphertext(block).unwrap();
            }
            assert_eq!(authentication.aad(&[]), Err(GcmError::Length));
            assert_eq!(authentication.finish(), tag);
            assert_eq!(bytes, ciphertext);
            for (index, block) in bytes.chunks_mut(chunk).enumerate() {
                engine
                    .transform_at(&iv, (index * chunk) as u64, block)
                    .unwrap();
            }
            assert_eq!(bytes, plaintext);
        }
        let mut unchanged = [7; 17];
        assert_eq!(
            engine.transform_at(&iv, Aes256Gcm::MAX_BYTES - 16, &mut unchanged),
            Err(GcmError::Length)
        );
        assert_eq!(unchanged, [7; 17]);
        assert_eq!(
            engine.seal(&iv, &[], &mut []),
            Ok(hex("fd2caa16a5832e76aa132c1453eeda7e"))
        );
    }
}
