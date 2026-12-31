use super::{
    der::{self, Reader},
    extensions::Extensions,
    names, time,
};
use crate::Ed25519;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X509Error {
    Encoding,
    Unsupported,
    Expired,
    Constraint,
    Signature,
}
pub struct X509Certificate<'a> {
    pub encoded: &'a [u8],
    pub signed_data: &'a [u8],
    pub signature: &'a [u8],
    pub subject: &'a [u8],
    pub issuer: &'a [u8],
    pub serial: &'a [u8],
    pub public_key: &'a [u8],
    pub not_before: i64,
    pub not_after: i64,
    pub version: u32,
    pub ed25519_signature: bool,
    pub ed25519_public_key: bool,
    extensions: Extensions<'a>,
}
fn algorithm(value: &[u8]) -> Result<bool, X509Error> {
    let mut r = Reader::new(value);
    let oid = r.take(6)?.value;
    der::oid(oid)?;
    let ed = oid == [0x2b, 0x65, 0x70];
    if !ed && r.peek().is_some() {
        r.read()?;
    }
    r.finish()?;
    Ok(ed)
}
impl<'a> X509Certificate<'a> {
    pub const MAX_BYTES: usize = 65536;
    pub fn parse(encoded: &'a [u8]) -> Result<Self, X509Error> {
        if encoded.len() > Self::MAX_BYTES {
            return Err(X509Error::Unsupported);
        }
        let outer = der::one(encoded, 0x30)?;
        let mut r = Reader::new(outer.value);
        let tbs = r.take(0x30)?;
        let signature_algorithm = r.take(0x30)?;
        let ed25519_signature = algorithm(signature_algorithm.value)?;
        let bits = r.take(3)?.value;
        let signature = der::bits(bits)?;
        if bits[0] != 0 || signature.is_empty() || (ed25519_signature && signature.len() != 64) {
            return Err(X509Error::Encoding);
        }
        r.finish()?;
        let mut t = Reader::new(tbs.value);
        let version = if t.peek() == Some(0xa0) {
            let explicit = t.take(0xa0)?;
            let n = der::integer(der::one(explicit.value, 2)?.value)?;
            if !(1..=2).contains(&n) {
                return Err(X509Error::Encoding);
            }
            n + 1
        } else {
            1
        };
        let serial_element = t.take(2)?;
        let serial = der::positive(serial_element.value)?;
        if serial_element.value.len() > 20 || serial.iter().all(|b| *b == 0) {
            return Err(X509Error::Encoding);
        }
        if t.take(0x30)?.encoded != signature_algorithm.encoded {
            return Err(X509Error::Encoding);
        }
        let issuer = t.take(0x30)?;
        names::name(issuer)?;
        if issuer.value.is_empty() {
            return Err(X509Error::Encoding);
        }
        let validity = t.take(0x30)?;
        let mut v = Reader::new(validity.value);
        let not_before = time::timestamp(v.read()?)?;
        let not_after = time::timestamp(v.read()?)?;
        v.finish()?;
        if not_before > not_after {
            return Err(X509Error::Encoding);
        }
        let subject = t.take(0x30)?;
        names::name(subject)?;
        let spki = t.take(0x30)?;
        let mut k = Reader::new(spki.value);
        let ed25519_public_key = algorithm(k.take(0x30)?.value)?;
        let bits = k.take(3)?.value;
        let public_key = der::bits(bits)?;
        if bits[0] != 0 || public_key.is_empty() {
            return Err(X509Error::Encoding);
        }
        if ed25519_public_key
            && (public_key.len() != 32
                || !Ed25519::validate_public_key(
                    public_key.try_into().map_err(|_| X509Error::Encoding)?,
                ))
        {
            return Err(X509Error::Encoding);
        }
        k.finish()?;
        let mut extensions = Extensions::default();
        let mut last = 0;
        while t.peek().is_some() {
            let e = t.read()?;
            let order = match e.tag {
                0x81 => 1,
                0x82 => 2,
                0xa3 => 3,
                _ => return Err(X509Error::Encoding),
            };
            if order <= last || version == 1 || (order == 3 && version != 3) {
                return Err(X509Error::Encoding);
            }
            last = order;
            if order == 3 {
                extensions = Extensions::parse(e.value)?;
            } else {
                der::bits(e.value)?;
            }
        }
        if subject.value.is_empty() && !extensions.critical_san {
            return Err(X509Error::Encoding);
        }
        Ok(Self {
            encoded,
            signed_data: tbs.encoded,
            signature,
            subject: subject.encoded,
            issuer: issuer.encoded,
            serial,
            public_key,
            not_before,
            not_after,
            version,
            ed25519_signature,
            ed25519_public_key,
            extensions,
        })
    }
    pub fn is_ca(&self) -> bool {
        self.extensions.ca
    }
    pub fn self_issued(&self) -> bool {
        self.subject == self.issuer
    }
    pub fn key_usage(&self) -> Option<u16> {
        self.extensions.key_usage
    }
    pub fn unsupported_constraints(&self) -> bool {
        self.extensions.unsupported
    }
    pub fn validate_at(&self, unix_time: i64, usage: u16, purpose: u32) -> Result<(), X509Error> {
        if !self.ed25519_signature || !self.ed25519_public_key || self.extensions.unsupported {
            return Err(X509Error::Unsupported);
        }
        if unix_time < self.not_before || unix_time > self.not_after {
            return Err(X509Error::Expired);
        }
        if usage & !0x1ff != 0 || !matches!(purpose, 0 | 1 | 2 | 3 | 4 | 8 | 9) {
            return Err(X509Error::Constraint);
        }
        if self
            .extensions
            .key_usage
            .is_some_and(|u| u & usage != usage)
        {
            return Err(X509Error::Constraint);
        }
        if purpose != 0
            && self
                .extensions
                .purposes
                .is_some_and(|m| m & (1 << 31) == 0 && m & (1 << purpose) == 0)
        {
            return Err(X509Error::Constraint);
        }
        Ok(())
    }
    pub fn validate_issuer(&self, issuer: &Self, ca_below: u32) -> Result<(), X509Error> {
        if !self.ed25519_signature || !issuer.ed25519_public_key {
            return Err(X509Error::Unsupported);
        }
        if self.issuer != issuer.subject
            || !issuer.is_ca()
            || issuer.key_usage().is_some_and(|u| u & (1 << 5) == 0)
            || issuer.extensions.path_limit.is_some_and(|n| ca_below > n)
        {
            return Err(X509Error::Constraint);
        }
        if let (Some(a), Some(b)) = (self.extensions.authority_id, issuer.extensions.subject_id) {
            if a != b {
                return Err(X509Error::Constraint);
            }
        }
        Ok(())
    }
    pub fn verify_issued_by(&self, issuer: &Self, ca_below: u32) -> Result<(), X509Error> {
        self.validate_issuer(issuer, ca_below)?;
        if !Ed25519::verify(
            issuer
                .public_key
                .try_into()
                .map_err(|_| X509Error::Encoding)?,
            self.signed_data,
            self.signature.try_into().map_err(|_| X509Error::Encoding)?,
        ) {
            return Err(X509Error::Signature);
        }
        Ok(())
    }
}
