//! Run inside a Wayland session with Vulkan available:
//! `cargo test -p gpui_ce_wgpu --lib failed_frames_release_surface_images -- --ignored`
use std::{ptr::NonNull, sync::Arc};

use gpui::{DevicePixels, Scene, Size};
use raw_window_handle::{RawWindowHandle, WaylandWindowHandle};
use wayland_client::{
    Connection, Dispatch, EventQueue, Proxy, QueueHandle, delegate_noop,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{wl_compositor, wl_registry, wl_surface},
};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

use super::{
    NativeBackend, NativeSurfaceTarget, SoftwareAdapterPolicy, WgpuAtlas, WgpuContext,
    create_surface,
};
use crate::{WgpuRenderer, WgpuSurfaceConfig};

#[derive(Default)]
struct WindowState {
    configured: bool,
}

delegate_noop!(WindowState: ignore wl_compositor::WlCompositor);
delegate_noop!(WindowState: ignore wl_surface::WlSurface);
delegate_noop!(WindowState: ignore xdg_toplevel::XdgToplevel);

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for WindowState {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for WindowState {
    fn event(
        _: &mut Self,
        shell: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            shell.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for WindowState {
    fn event(
        state: &mut Self,
        surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            surface.ack_configure(serial);
            state.configured = true;
        }
    }
}

const WINDOW_SIZE: Size<DevicePixels> = Size {
    width: DevicePixels(128),
    height: DevicePixels(128),
};

/// A compositor-configured Wayland toplevel, destroyed on drop after anything
/// rendering to it that was created later.
struct TestWindow {
    connection: Connection,
    events: EventQueue<WindowState>,
    state: WindowState,
    surface: wl_surface::WlSurface,
    shell_surface: xdg_surface::XdgSurface,
    toplevel: xdg_toplevel::XdgToplevel,
}

impl TestWindow {
    fn open(title: &str) -> Self {
        let connection = Connection::connect_to_env().expect("Wayland connection");
        let (globals, mut events) = registry_queue_init::<WindowState>(&connection).unwrap();
        let queue = events.handle();
        let compositor: wl_compositor::WlCompositor = globals.bind(&queue, 1..=4, ()).unwrap();
        let shell: xdg_wm_base::XdgWmBase = globals.bind(&queue, 1..=1, ()).unwrap();
        let surface = compositor.create_surface(&queue, ());
        let shell_surface = shell.get_xdg_surface(&surface, &queue, ());
        let toplevel = shell_surface.get_toplevel(&queue, ());
        toplevel.set_title(title.into());
        surface.commit();
        let mut state = WindowState::default();
        events.roundtrip(&mut state).unwrap();
        assert!(
            state.configured,
            "compositor must configure the test window"
        );
        connection.flush().unwrap();
        Self {
            connection,
            events,
            state,
            surface,
            shell_surface,
            toplevel,
        }
    }

    fn roundtrip(&mut self) {
        self.events.roundtrip(&mut self.state).unwrap();
    }

    /// Selects an adapter against a real Vulkan swapchain for this window and
    /// creates a renderer as a window's first renderer is created.
    fn first_renderer(&self) -> (WgpuRenderer, wgpu::SurfaceConfiguration) {
        let instance = NativeBackend::Vulkan.instance(Some(Box::new(self.connection.backend())));
        let handle =
            WaylandWindowHandle::new(NonNull::new(self.surface.id().as_ptr().cast()).unwrap());
        let gpu_surface = create_surface(
            &instance.raw,
            NativeSurfaceTarget::Window(RawWindowHandle::Wayland(handle)),
        )
        .unwrap();
        let config = WgpuSurfaceConfig {
            size: WINDOW_SIZE,
            transparent: false,
            preferred_present_mode: None,
        };
        let (context, applied_configuration) = WgpuContext::new_with_adapter_policy(
            instance,
            &gpu_surface,
            &config,
            None,
            SoftwareAdapterPolicy::Allow,
            None,
        )
        .unwrap();
        let renderer = WgpuRenderer::new_internal(
            None,
            &context,
            Some(gpu_surface),
            Some(applied_configuration.clone()),
            config,
            None,
            None,
            Arc::new(WgpuAtlas::from_context(&context)),
        )
        .unwrap();
        (renderer, applied_configuration)
    }
}

impl Drop for TestWindow {
    fn drop(&mut self) {
        self.toplevel.destroy();
        self.shell_surface.destroy();
        self.surface.destroy();
        self.connection.flush().unwrap();
    }
}

#[test]
#[ignore = "requires a Wayland compositor and Vulkan; opens a temporary test window"]
fn adapter_selection_configures_the_surface_the_renderer_presents_with() {
    let mut window = TestWindow::open("GPUI surface configuration test");
    let (mut renderer, applied_configuration) = window.first_renderer();

    assert_eq!(
        (applied_configuration.width, applied_configuration.height),
        (128, 128),
        "selection must configure the window's size, not a probe size"
    );
    assert_eq!(
        renderer.target.configuration(),
        &applied_configuration,
        "the renderer must not need to configure the surface again"
    );
    let mut scene = Scene::default();
    scene.finish();
    assert!(
        renderer.draw(&scene),
        "a frame must present without reconfiguring"
    );
    window.roundtrip();
}

#[test]
#[ignore = "requires a Wayland compositor and Vulkan; opens a temporary test window"]
fn failed_frames_release_surface_images() {
    // Use a real Vulkan swapchain: a headless texture cannot expose exhausted
    // presentation images.
    let mut window = TestWindow::open("GPUI surface recovery test");
    let (mut renderer, _) = window.first_renderer();
    let mut scene = Scene::default();
    scene.finish();
    assert!(renderer.draw(&scene), "initial frame must present");
    window.roundtrip();

    for attempt in 0..8 {
        // Exercise the existing failure path in begin_frame, after draw has
        // acquired an image. Do not mock acquisition or call recovery ourselves.
        renderer.faults.consecutive_failed_frames = 5;
        *renderer.faults.pending_error.lock().unwrap() = Some("injected frame error".into());
        assert!(!renderer.draw(&scene), "injected frame {attempt} must fail");
        assert!(
            renderer.faults.pending_error.lock().unwrap().is_none(),
            "frame {attempt} never reached rendering: surface images were exhausted"
        );
        window.roundtrip();
    }
    assert!(
        renderer.draw(&scene),
        "healthy frame must present after repeated failures"
    );
}
