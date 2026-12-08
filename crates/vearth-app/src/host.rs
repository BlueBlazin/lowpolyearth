//! The application window as seen by rendering and UI code.
//!
//! Natively this wraps a winit window. In the browser the app renders into an
//! `OffscreenCanvas` owned by the root worker; the page's main thread sends
//! resize and input events in, and this type posts page-level requests
//! (cursor visibility, title) back out.

#[cfg(target_arch = "wasm32")]
use crate::gfx::{ENGINE_RENDER_HEIGHT, ENGINE_RENDER_WIDTH};
use crate::input::PhysicalSize;

/// Natively the swapchain and egui run at the window's true physical Retina
/// resolution while internal 3D rendering scales cleanly via TAAU.
#[cfg(not(target_arch = "wasm32"))]
pub struct Window {
    inner: std::sync::Arc<winit::window::Window>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Window {
    pub fn new(inner: std::sync::Arc<winit::window::Window>) -> Self {
        Self { inner }
    }

    /// Retained for compatibility; internal scale is managed by the renderer.
    pub fn set_max_pixel_ratio(&self, _cap: Option<f64>) -> bool {
        false
    }

    /// Window events pass through in native physical display coordinates.
    pub fn to_render(&self, event: crate::input::WindowEvent) -> crate::input::WindowEvent {
        event
    }

    pub fn winit(&self) -> &winit::window::Window {
        &self.inner
    }

    pub fn winit_arc(&self) -> std::sync::Arc<winit::window::Window> {
        self.inner.clone()
    }

    pub fn request_redraw(&self) {
        self.inner.request_redraw();
    }

    pub fn set_cursor_visible(&self, visible: bool) {
        self.inner.set_cursor_visible(visible);
    }

    pub fn set_title(&self, title: &str) {
        self.inner.set_title(title);
    }

    /// True physical window size in display pixels.
    pub fn inner_size(&self) -> PhysicalSize<u32> {
        let size = self.inner.inner_size();
        PhysicalSize::new(size.width.max(1), size.height.max(1))
    }

    /// Native display pixels per logical point for crisp Retina egui rendering.
    pub fn scale_factor(&self) -> f64 {
        self.inner.scale_factor().clamp(0.5, 4.0)
    }

    pub fn focus_window(&self) {
        self.inner.focus_window();
    }
}

#[cfg(target_arch = "wasm32")]
pub use web::Window;

#[cfg(target_arch = "wasm32")]
mod web {
    use super::PhysicalSize;
    use std::cell::{Cell, RefCell};
    use wasm_bindgen::JsCast;

    /// The canvas the app renders into. Lives on the root worker only.
    pub struct Window {
        canvas: web_sys::OffscreenCanvas,
        size: Cell<PhysicalSize<u32>>,
        scale_factor: Cell<f64>,
        redraw_requested: Cell<bool>,
        cursor_visible: Cell<Option<bool>>,
        title: RefCell<String>,
    }

    impl Window {
        pub fn new(canvas: web_sys::OffscreenCanvas, _size: PhysicalSize<u32>, scale: f64) -> Self {
            Self {
                canvas,
                size: Cell::new(PhysicalSize::new(
                    super::ENGINE_RENDER_WIDTH,
                    super::ENGINE_RENDER_HEIGHT,
                )),
                scale_factor: Cell::new(scale),
                redraw_requested: Cell::new(true),
                cursor_visible: Cell::new(None),
                title: RefCell::new(String::new()),
            }
        }

        pub fn canvas(&self) -> &web_sys::OffscreenCanvas {
            &self.canvas
        }

        /// Locks render size to 1920×1080 while updating the page scale factor.
        pub fn set_size(&self, _size: PhysicalSize<u32>, scale_factor: f64) {
            self.size.set(PhysicalSize::new(
                super::ENGINE_RENDER_WIDTH,
                super::ENGINE_RENDER_HEIGHT,
            ));
            self.scale_factor.set(scale_factor);
        }

        /// Returns and clears the pending redraw request.
        pub fn take_redraw_request(&self) -> bool {
            self.redraw_requested.replace(false)
        }

        pub fn request_redraw(&self) {
            self.redraw_requested.set(true);
        }

        pub fn set_cursor_visible(&self, visible: bool) {
            if self.cursor_visible.replace(Some(visible)) != Some(visible) {
                post_to_page("cursorVisible", visible.into());
            }
        }

        pub fn set_title(&self, title: &str) {
            if *self.title.borrow() != title {
                *self.title.borrow_mut() = title.to_owned();
                post_to_page("title", title.into());
            }
        }

        pub fn inner_size(&self) -> PhysicalSize<u32> {
            self.size.get()
        }

        pub fn scale_factor(&self) -> f64 {
            self.scale_factor.get()
        }

        pub fn focus_window(&self) {}
    }

    /// Sends a `{ type, value }` request to the page's main thread.
    pub fn post_to_page(kind: &str, value: wasm_bindgen::JsValue) {
        let message = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&message, &"type".into(), &kind.into());
        let _ = js_sys::Reflect::set(&message, &"value".into(), &value);
        let scope = js_sys::global().unchecked_into::<web_sys::DedicatedWorkerGlobalScope>();
        if let Err(error) = scope.post_message(&message) {
            log::warn!("could not post {kind} to the page: {error:?}");
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use web::post_to_page;

/// Whether the host reports under 8 GB of memory. Native builds target Macs
/// that meet the app's requirements; browsers report a coarse
/// `navigator.deviceMemory`.
pub fn low_memory() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    return false;
    #[cfg(target_arch = "wasm32")]
    {
        use wasm_bindgen::JsCast;
        static LOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *LOW.get_or_init(|| {
            let navigator = js_sys::global()
                .unchecked_into::<web_sys::WorkerGlobalScope>()
                .navigator();
            js_sys::Reflect::get(&navigator, &"deviceMemory".into())
                .ok()
                .and_then(|memory| memory.as_f64())
                .is_some_and(|gigabytes| gigabytes < 8.0)
        })
    }
}

/// Whether the platform's shortcut modifier is Command (macOS) rather than
/// Ctrl, for labels; input handling accepts either.
pub fn command_modifier_is_cmd() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    return cfg!(target_os = "macos");
    #[cfg(target_arch = "wasm32")]
    {
        use wasm_bindgen::JsCast;
        static MAC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *MAC.get_or_init(|| {
            js_sys::global()
                .unchecked_into::<web_sys::WorkerGlobalScope>()
                .navigator()
                .user_agent()
                .is_ok_and(|agent| agent.contains("Mac"))
        })
    }
}
