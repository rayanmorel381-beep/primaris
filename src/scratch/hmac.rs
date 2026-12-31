use super::{constant_time_eq, SecretBytes, Sha256, Sha512};

macro_rules! hmac {
    ($name:ident, $hash:ident, $block:literal, $size:literal) => {
        #[derive(Clone)]
        pub struct $name {
            inner: $hash,
            outer: $hash,
        }

        impl $name {
            pub fn new(key: &[u8]) -> Self {
                let mut pad = SecretBytes::new([0u8; $block]);
                if key.len() > pad.len() {
                    let digest = SecretBytes::new($hash::digest(key));
                    pad[..$size].copy_from_slice(&digest[..]);
                } else {
                    pad[..key.len()].copy_from_slice(key);
                }
                for byte in pad.iter_mut() {
                    *byte ^= 0x36;
                }
                let mut inner = $hash::new();
                inner.update(&pad[..]);
                for byte in pad.iter_mut() {
                    *byte ^= 0x36 ^ 0x5c;
                }
                let mut outer = $hash::new();
                outer.update(&pad[..]);
                Self { inner, outer }
            }

            pub fn update(&mut self, bytes: &[u8]) {
                self.inner.update(bytes);
            }

            pub fn finish(mut self) -> [u8; $size] {
                let digest = SecretBytes::new(self.inner.finish());
                self.outer.update(&digest[..]);
                self.outer.finish()
            }

            pub fn digest(key: &[u8], parts: &[&[u8]]) -> [u8; $size] {
                let mut mac = Self::new(key);
                for part in parts {
                    mac.update(part);
                }
                mac.finish()
            }

            pub fn verify(self, expected: &[u8; $size]) -> bool {
                let actual = SecretBytes::new(self.finish());
                constant_time_eq(&actual[..], expected)
            }
        }
    };
}

hmac!(HmacSha256, Sha256, 64, 32);
hmac!(HmacSha512, Sha512, 128, 64);
