use super::{
    certificate::X509Error,
    der::{self, Reader, Result},
    names,
};
#[derive(Default)]
pub(super) struct Extensions<'a> {
    pub ca: bool,
    pub path_limit: Option<u32>,
    pub key_usage: Option<u16>,
    pub purposes: Option<u32>,
    pub subject_id: Option<&'a [u8]>,
    pub authority_id: Option<&'a [u8]>,
    pub critical_san: bool,
    pub unsupported: bool,
}
impl<'a> Extensions<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let sequence = der::one(bytes, 0x30)?;
        if sequence.value.is_empty() {
            return Err(X509Error::Encoding);
        }
        let mut reader = Reader::new(sequence.value);
        let mut result = Self::default();
        let mut seen = [None; 64];
        let mut count = 0;
        while reader.peek().is_some() {
            if count == seen.len() {
                return Err(X509Error::Unsupported);
            }
            let mut extension = Reader::new(reader.take(0x30)?.value);
            let oid = extension.take(6)?.value;
            der::oid(oid)?;
            if seen[..count].contains(&Some(oid)) {
                return Err(X509Error::Encoding);
            }
            seen[count] = Some(oid);
            count += 1;
            let critical = if extension.peek() == Some(1) {
                if extension.take(1)?.value != [255] {
                    return Err(X509Error::Encoding);
                }
                true
            } else {
                false
            };
            let value = extension.take(4)?.value;
            extension.finish()?;
            match oid {
                [0x55, 0x1d, 19] => {
                    let mut r = Reader::new(der::one(value, 0x30)?.value);
                    if r.peek() == Some(1) {
                        if r.take(1)?.value != [255] {
                            return Err(X509Error::Encoding);
                        }
                        result.ca = true;
                    }
                    if r.peek() == Some(2) {
                        result.path_limit = Some(der::integer(r.take(2)?.value)?);
                    }
                    r.finish()?;
                    if !result.ca && result.path_limit.is_some() {
                        return Err(X509Error::Encoding);
                    }
                }
                [0x55, 0x1d, 15] => {
                    let value = der::one(value, 3)?.value;
                    let bits = der::bits(value)?;
                    if bits.is_empty()
                        || bits.len() > 2
                        || bits.last() == Some(&0)
                        || bits.last().unwrap().trailing_zeros() != u32::from(value[0])
                    {
                        return Err(X509Error::Encoding);
                    }
                    let mut usage = 0u16;
                    for i in 0..bits.len() * 8 - usize::from(value[0]) {
                        if i > 8 {
                            return Err(X509Error::Encoding);
                        }
                        usage |= u16::from((bits[i / 8] >> (7 - i % 8)) & 1) << i;
                    }
                    if usage & ((1 << 7) | (1 << 8)) != 0 && usage & (1 << 4) == 0 {
                        return Err(X509Error::Encoding);
                    }
                    result.key_usage = Some(usage);
                }
                [0x55, 0x1d, 37] => {
                    let mut r = Reader::new(der::one(value, 0x30)?.value);
                    if r.peek().is_none() {
                        return Err(X509Error::Encoding);
                    }
                    let mut mask = 0u32;
                    while r.peek().is_some() {
                        let oid = r.take(6)?.value;
                        der::oid(oid)?;
                        match oid {
                            [0x55, 0x1d, 37, 0] => mask |= 1 << 31,
                            [0x2b, 6, 1, 5, 5, 7, 3, n @ (1 | 2 | 3 | 4 | 8 | 9)] => {
                                mask |= 1u32 << n
                            }
                            _ => {
                                if critical {
                                    result.unsupported = true;
                                }
                            }
                        }
                    }
                    result.purposes = Some(mask);
                }
                [0x55, 0x1d, 14] => {
                    let value = der::one(value, 4)?.value;
                    if value.is_empty() {
                        return Err(X509Error::Encoding);
                    }
                    result.subject_id = Some(value);
                }
                [0x55, 0x1d, 35] => {
                    let mut r = Reader::new(der::one(value, 0x30)?.value);
                    let mut last = 0;
                    let mut names = false;
                    let mut serial = false;
                    while r.peek().is_some() {
                        let e = r.read()?;
                        let order = match e.tag {
                            0x80 => 1,
                            0xa1 => 2,
                            0x82 => 3,
                            _ => return Err(X509Error::Encoding),
                        };
                        if order <= last || e.value.is_empty() {
                            return Err(X509Error::Encoding);
                        }
                        last = order;
                        match e.tag {
                            0x80 => result.authority_id = Some(e.value),
                            0xa1 => {
                                names = true;
                                let mut n = Reader::new(e.value);
                                while n.peek().is_some() {
                                    n.read()?;
                                }
                            }
                            _ => {
                                der::positive(e.value)?;
                                serial = true;
                            }
                        }
                    }
                    result.unsupported |= names || serial;
                    if names != serial {
                        return Err(X509Error::Encoding);
                    }
                }
                [0x55, 0x1d, 17] => {
                    let supported = names::alternatives(value)?;
                    result.critical_san = critical && supported;
                    result.unsupported |= critical && !supported;
                }
                [0x55, 0x1d, 30 | 32 | 33 | 36 | 54] => result.unsupported = true,
                _ => result.unsupported |= critical,
            }
        }
        if result.key_usage.is_some_and(|u| u & (1 << 5) != 0) && !result.ca {
            return Err(X509Error::Encoding);
        }
        Ok(result)
    }
}
