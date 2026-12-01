//! Window lifecycle and per-frame state for native and WebAssembly applications.

mod app;
mod context;
mod input;
mod runner;

pub use app::{App, AppImpl};
pub use context::{AppContext, FrameContext};
pub use input::InputState;
