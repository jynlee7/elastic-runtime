//! Stage 3 elastic resizing: decides the runtime's memory budget as games start and quit, and
//! runs the process that applies it.

mod controller;
pub mod games;
pub mod runtime;
pub mod script;
pub mod signal;
pub mod socket;

pub use controller::{Candidate, Cause, Config, Controller, Input, Step, Target};
