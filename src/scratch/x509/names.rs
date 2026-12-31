use super::{
    certificate::X509Error,
    der::{self, Element, Reader, Result},
};
pub(super) fn name(element: Element<'_>) -> Result<()> {
    let mut rdns = Reader::new(element.value);
    while rdns.peek().is_some() {
        let set = rdns.take(0x31)?;
        if set.value.is_empty() {
            return Err(X509Error::Encoding);
        }
        let mut values = Reader::new(set.value);
        let mut previous: Option<&[u8]> = None;
        while values.peek().is_some() {
            let entry = values.take(0x30)?;
            if previous.is_some_and(|p| p > entry.encoded) {
                return Err(X509Error::Encoding);
            }
            previous = Some(entry.encoded);
            let mut value = Reader::new(entry.value);
            der::oid(value.take(6)?.value)?;
            let text = value.read()?;
            if text.value.is_empty() {
                return Err(X509Error::Encoding);
            }
            match text.tag {
                12 => {
                    core::str::from_utf8(text.value).map_err(|_| X509Error::Encoding)?;
                }
                19 => {
                    if !text
                        .value
                        .iter()
                        .all(|b| b.is_ascii_alphanumeric() || b" '()+,-./:=?".contains(b))
                    {
                        return Err(X509Error::Encoding);
                    }
                }
                22 => {
                    if !text.value.is_ascii() {
                        return Err(X509Error::Encoding);
                    }
                }
                20 => {}
                30 => {
                    if text.value.len() % 2 != 0
                        || text
                            .value
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .any(|b| (0xd800..=0xdfff).contains(&u16::from_be_bytes(*b)))
                    {
                        return Err(X509Error::Encoding);
                    }
                }
                28 => {
                    if text.value.len() % 4 != 0
                        || text
                            .value
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .any(|b| char::from_u32(u32::from_be_bytes(*b)).is_none())
                    {
                        return Err(X509Error::Encoding);
                    }
                }
                _ => return Err(X509Error::Unsupported),
            }
            value.finish()?;
        }
    }
    Ok(())
}
pub(super) fn alternatives(bytes: &[u8]) -> Result<bool> {
    let seq = der::one(bytes, 0x30)?;
    if seq.value.is_empty() {
        return Err(X509Error::Encoding);
    }
    let mut names = Reader::new(seq.value);
    let mut supported = true;
    while names.peek().is_some() {
        let e = names.read()?;
        match e.tag {
            0x81 | 0x82 | 0x86 => {
                if e.value.is_empty() || !e.value.is_ascii() || e.value.contains(&0) {
                    return Err(X509Error::Encoding);
                }
            }
            0x87 => {
                if !matches!(e.value.len(), 4 | 16) {
                    return Err(X509Error::Encoding);
                }
            }
            0xa4 => name(der::one(e.value, 0x30)?)?,
            0x88 => der::oid(e.value)?,
            0xa0 | 0xa3 | 0xa5 => {
                supported = false;
            }
            _ => return Err(X509Error::Encoding),
        }
    }
    Ok(supported)
}
