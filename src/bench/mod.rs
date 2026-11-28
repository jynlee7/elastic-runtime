//! Measurements that decide the runtime's design. All kernel access goes through [`sys`],
//! the only module here with `unsafe`.

pub mod menu;
pub mod pair;
pub mod prefetch;
pub mod preflight;
pub mod release;
pub mod resize;
pub mod serve;
pub mod synth;
pub(crate) mod sys;
pub mod warm;
