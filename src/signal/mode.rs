#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Dense,
    Sequential,
    Wave,
    Event,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::Dense, Mode::Sequential, Mode::Wave, Mode::Event];

    pub fn as_u8(self) -> u8 {
        match self {
            Mode::Dense => 0,
            Mode::Sequential => 1,
            Mode::Wave => 2,
            Mode::Event => 3,
        }
    }

    pub fn from_u8(value: u8) -> Option<Mode> {
        match value {
            0 => Some(Mode::Dense),
            1 => Some(Mode::Sequential),
            2 => Some(Mode::Wave),
            3 => Some(Mode::Event),
            _ => None,
        }
    }
}
