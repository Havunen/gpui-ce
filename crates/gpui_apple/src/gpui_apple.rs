#![cfg(target_os = "macos")]
//! Shared Apple platform support for GPUI.
//!
//! This crate contains the Metal renderer, GPU resource management and
//! display-link frame pacing shared by GPUI's Apple platform backends.

pub mod display_link;
mod metal_atlas;
pub mod metal_renderer;
