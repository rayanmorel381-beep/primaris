#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meta {
    pub phase: f32,
    pub distance: u32,
    pub event_mask: u32,
}

impl Meta {
    pub const NEUTRAL: Meta = Meta {
        phase: 0.0,
        distance: 0,
        event_mask: 0,
    };
}
