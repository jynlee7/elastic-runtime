//! Stage 2 streaming loader. This PR holds the pure parts: the residency ledger, the policy
//! trait with `Lru`, and the trace format. Nothing here makes a syscall.

pub mod ledger;
pub mod policy;
pub(crate) mod sys;
pub mod trace;
