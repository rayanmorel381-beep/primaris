use super::hmac::HmacSha256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrbgError {
    SeedLength,
    InputLength,
    RequestLength,
    ReseedRequired,
}
#[derive(Clone)]
pub struct HmacDrbg {
    key: [u8; 32],
    value: [u8; 32],
    reseed_counter: u64,
}
impl HmacDrbg {
    pub const MAX_REQUEST_BYTES: usize = 65_536;
    pub const RESEED_INTERVAL: u64 = 1 << 48;
    pub fn new(entropy: &[u8], nonce: &[u8], personalization: &[u8]) -> Result<Self, DrbgError> {
        if [entropy.len(), nonce.len(), personalization.len()]
            .into_iter()
            .any(|length| length as u64 > 1u64 << 32)
        {
            return Err(DrbgError::InputLength);
        }
        if entropy.len() < 32 || nonce.len() < 16 {
            return Err(DrbgError::SeedLength);
        }
        let mut state = Self {
            key: [0; 32],
            value: [1; 32],
            reseed_counter: 1,
        };
        state.update(&[entropy, nonce, personalization]);
        Ok(state)
    }
    fn update(&mut self, parts: &[&[u8]]) {
        for separator in [0u8, 1] {
            let mut mac = HmacSha256::new(&self.key);
            mac.update(&self.value);
            mac.update(&[separator]);
            for part in parts {
                mac.update(part);
            }
            self.key = mac.finish();
            self.value = HmacSha256::digest(&self.key, &[&self.value]);
            if parts.iter().all(|part| part.is_empty()) {
                break;
            }
        }
    }
    pub fn reseed(&mut self, entropy: &[u8], additional: &[u8]) -> Result<(), DrbgError> {
        if entropy.len() as u64 > 1u64 << 32 || additional.len() as u64 > 1u64 << 32 {
            return Err(DrbgError::InputLength);
        }
        if entropy.len() < 32 {
            return Err(DrbgError::SeedLength);
        }
        self.update(&[entropy, additional]);
        self.reseed_counter = 1;
        Ok(())
    }
    pub fn generate(&mut self, output: &mut [u8], additional: &[u8]) -> Result<(), DrbgError> {
        if additional.len() as u64 > 1u64 << 32 {
            return Err(DrbgError::InputLength);
        }
        if output.is_empty() || output.len() > Self::MAX_REQUEST_BYTES {
            return Err(DrbgError::RequestLength);
        }
        if self.reseed_counter > Self::RESEED_INTERVAL {
            return Err(DrbgError::ReseedRequired);
        }
        if !additional.is_empty() {
            self.update(&[additional]);
        }
        for chunk in output.chunks_mut(32) {
            self.value = HmacSha256::digest(&self.key, &[&self.value]);
            chunk.copy_from_slice(&self.value[..chunk.len()]);
        }
        self.update(&[additional]);
        self.reseed_counter += 1;
        Ok(())
    }
}
impl Drop for HmacDrbg {
    fn drop(&mut self) {
        for byte in self.key.iter_mut().chain(self.value.iter_mut()) {
            unsafe { core::ptr::write_volatile(byte, 0) };
        }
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
    fn nist_cavp_instantiate_reseed_personalization_and_prediction_resistance() {
        {
            let mut generator = HmacDrbg::new(
                &hex::<32>("ca851911349384bffe89de1cbdc46e6831e44d34a4fb935ee285dd14b71a7488"),
                &hex::<16>("659ba96c601dc69fc902940805ec0ca8"),
                &hex::<0>(""),
            )
            .unwrap();
            let mut output = [0u8; 128];
            generator.generate(&mut output, &hex::<0>("")).unwrap();
            generator.generate(&mut output, &hex::<0>("")).unwrap();
            assert_eq!(output, hex::<128>("e528e9abf2dece54d47c7e75e5fe302149f817ea9fb4bee6f4199697d04d5b89d54fbb978a15b5c443c9ec21036d2460b6f73ebad0dc2aba6e624abf07745bc107694bb7547bb0995f70de25d6b29e2d3011bb19d27676c07162c8b5ccde0668961df86803482cb37ed6d5c0bb8d50cf1f50d476aa0458bdaba806f48be9dcb8"));
            generator.reseed_counter = HmacDrbg::RESEED_INTERVAL + 1;
            let unchanged = output;
            assert_eq!(
                generator.generate(&mut output, &[]),
                Err(DrbgError::ReseedRequired)
            );
            assert_eq!(output, unchanged);
            assert_eq!(generator.reseed(&[0; 31], &[]), Err(DrbgError::SeedLength));
            assert_eq!(
                generator.generate(&mut [], &[]),
                Err(DrbgError::RequestLength)
            );
        }
        {
            let mut generator = HmacDrbg::new(
                &hex::<32>("cdb0d9117cc6dbc9ef9dcb06a97579841d72dc18b2d46a1cb61e314012bdf416"),
                &hex::<16>("d0c0d01d156016d0eb6b7e9c7c3c8da8"),
                &hex::<32>("6f0fb9eab3f9ea7ab0a719bfa879bf0aaed683307fda0c6d73ce018b6e34faaa"),
            )
            .unwrap();
            let mut output = [0u8; 128];
            generator
                .reseed(
                    &hex::<32>("8ec6f7d5a8e2e88f43986f70b86e050d07c84b931bcf18e601c5a3eee3064c82"),
                    &hex::<32>("1ab4ca9014fa98a55938316de8ba5a68c629b0741bdd058c4d70c91cda5099b3"),
                )
                .unwrap();
            generator
                .generate(
                    &mut output,
                    &hex::<32>("16e2d0721b58d839a122852abd3bf2c942a31c84d82fca74211871880d7162ff"),
                )
                .unwrap();
            generator
                .generate(
                    &mut output,
                    &hex::<32>("53686f042a7b087d5d2eca0d2a96de131f275ed7151189f7ca52deaa78b79fb2"),
                )
                .unwrap();
            assert_eq!(output, hex::<128>("dda04a2ca7b8147af1548f5d086591ca4fd951a345ce52b3cd49d47e84aa31a183e31fbc42a1ff1d95afec7143c8008c97bc2a9c091df0a763848391f68cb4a366ad89857ac725a53b303ddea767be8dc5f605b1b95f6d24c9f06be65a973a089320b3cc42569dcfd4b92b62a993785b0301b3fc452445656fce22664827b88f"));
            generator.reseed_counter = HmacDrbg::RESEED_INTERVAL + 1;
            let unchanged = output;
            assert_eq!(
                generator.generate(&mut output, &[]),
                Err(DrbgError::ReseedRequired)
            );
            assert_eq!(output, unchanged);
            assert_eq!(generator.reseed(&[0; 31], &[]), Err(DrbgError::SeedLength));
            assert_eq!(
                generator.generate(&mut [], &[]),
                Err(DrbgError::RequestLength)
            );
        }
        {
            let mut generator = HmacDrbg::new(
                &hex::<32>("4294671d493dc085b5184607d7de2ff2b6aceb734a1b026f6cfee7c5a90f03da"),
                &hex::<16>("d071544e599235d5eb38b64b551d2a6e"),
                &hex::<32>("63bc769ae1d95a98bde870e4db7776297041d37c8a5c688d4e024b78d83f4d78"),
            )
            .unwrap();
            let mut output = [0u8; 128];
            generator
                .reseed(
                    &hex::<32>("db9b4790b62336fbb9a684b82947065393eeef8f57bd2477141ad17e776dac34"),
                    &hex::<32>("28848becd3f47696f124f4b14853a456156f69be583a7d4682cff8d44b39e1d3"),
                )
                .unwrap();
            generator.generate(&mut output, &[]).unwrap();
            generator
                .reseed(
                    &hex::<32>("4a9abe80f6f522f29878bedf8245b27940a76471006fb4a4110beb4decb6c341"),
                    &hex::<32>("8bfce0b7132661c3cd78175d83926f643e36f7608eec2c5dac3ddcbacc8c2182"),
                )
                .unwrap();
            generator.generate(&mut output, &[]).unwrap();
            assert_eq!(output, hex::<128>("e580dc969194b2b18a97478aef9d1a72390aff14562747bf080d741527a6655ce7fc135325b457483a9f9c70f91165a811cf4524b50d51199a0df3bd60d12abac27d0bf6618e6b114e05420352e23f3603dfe8a225dc19b3d1fff1dc245dc6b1df24c741744bec3f9437dbbf222df84881a457a589e7815ef132f686b760f012"));
            generator.reseed_counter = HmacDrbg::RESEED_INTERVAL + 1;
            let unchanged = output;
            assert_eq!(
                generator.generate(&mut output, &[]),
                Err(DrbgError::ReseedRequired)
            );
            assert_eq!(output, unchanged);
            assert_eq!(generator.reseed(&[0; 31], &[]), Err(DrbgError::SeedLength));
            assert_eq!(
                generator.generate(&mut [], &[]),
                Err(DrbgError::RequestLength)
            );
        }
    }
}
