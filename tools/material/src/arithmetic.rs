//! Platform libm functions can differ by one ULP, enough to change a PNG.
//! Original recipes retain their native arithmetic; portable-v1 uses the same
//! pinned software math on all targets. Pass it through the evaluation context,
//! never through a global flag that could leak between simultaneous renders.
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Arithmetic {
    #[default]
    Native,
    PortableV1,
}
impl Arithmetic {
    pub fn is_native(&self) -> bool {
        matches!(self, Self::Native)
    }
    pub fn pow(self, x: f32, e: f32) -> f32 {
        match self {
            Self::Native => x.powf(e),
            Self::PortableV1 => libm::powf(x, e),
        }
    }
    pub fn sin_cos(self, x: f32) -> (f32, f32) {
        match self {
            Self::Native => x.sin_cos(),
            Self::PortableV1 => libm::sincosf(x),
        }
    }
    pub fn sin(self, x: f32) -> f32 {
        match self {
            Self::Native => x.sin(),
            Self::PortableV1 => libm::sinf(x),
        }
    }
    pub fn cos(self, x: f32) -> f32 {
        match self {
            Self::Native => x.cos(),
            Self::PortableV1 => libm::cosf(x),
        }
    }
}
