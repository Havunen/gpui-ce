mod wgpu_atlas;
mod wgpu_context;
mod wgpu_renderer;

#[cfg(all(any(test, feature = "test-support"), not(target_family = "wasm")))]
#[doc(hidden)]
pub mod test_gpu;

pub use wgpu;
pub use wgpu_atlas::*;
pub use wgpu_context::*;
#[cfg(all(feature = "test-support", not(target_family = "wasm")))]
pub use wgpu_renderer::WgpuHeadlessRenderer;
pub use wgpu_renderer::{
    FontRasterizationSettings, GpuContext, SubpixelOrder, WgpuRenderer, WgpuSurfaceConfig,
};

pub use wgpu_renderer::RecoveryPending;
