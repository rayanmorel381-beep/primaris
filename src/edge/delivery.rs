use crate::signal::NodeId;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Delivery {
    pub delay: u32,
    pub phase: f32,
    pub decay: f32,
    pub target: NodeId,
    pub deliver: bool,
}
