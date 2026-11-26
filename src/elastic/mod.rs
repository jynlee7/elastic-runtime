//! Stage 3 elastic resizing: decides the runtime's memory budget as games start and quit.

mod controller;

pub use controller::{Cause, Config, Controller, Input, Step, Target};
