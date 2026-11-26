//! Measurements that decide the runtime's design. All kernel access goes through [`sys`],
//! the only module here with `unsafe`.

pub mod release;
mod sys;
pub mod warm;
