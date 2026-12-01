use std::sync::OnceLock;

use crate::bindings::Windows::UI::Color;
use crate::bindings::Windows::UI::ViewManagement::{UIColorType, UISettings};
use crate::bindings::Windows::Win32::*;
use gpui_util::ResultExt;
use windows_core::BOOL;

use crate::*;
use gpui::*;

/// Some handle-returning APIs use either NULL or INVALID_HANDLE_VALUE for failure.
pub(crate) fn invalid_handle<T>(handle: *mut T) -> bool {
    handle.is_null() || handle.addr() == usize::MAX
}

pub(crate) fn non_null_handle<T>(handle: *mut T) -> windows_core::Result<*mut T> {
    if handle.is_null() {
        Err(windows_core::Error::from_thread())
    } else {
        Ok(handle)
    }
}

/// Collect a native out parameter only after the call succeeds.
pub(crate) fn com_output<T: Default>(
    call: impl FnOnce(&mut T) -> windows_core::HRESULT,
) -> windows_core::Result<T> {
    let mut value = T::default();
    call(&mut value).ok()?;
    Ok(value)
}

/// The factory must return an owned interface matching the requested IID on success.
pub(crate) unsafe fn create_interface<T: windows_core::Interface>(
    call: impl FnOnce(&windows_core::GUID, *mut *mut std::ffi::c_void) -> windows_core::HRESULT,
) -> windows_core::Result<T> {
    let raw = com_output(|out| call(&T::IID, out))?;
    if raw.is_null() {
        return Err(E_POINTER.into());
    }
    Ok(unsafe { T::from_raw(raw) })
}

pub(crate) trait HiLoWord {
    fn hiword(&self) -> u16;
    fn loword(&self) -> u16;
    fn signed_hiword(&self) -> i16;
    fn signed_loword(&self) -> i16;
}

impl HiLoWord for WPARAM {
    fn hiword(&self) -> u16 {
        ((*self >> 16) & 0xFFFF) as u16
    }

    fn loword(&self) -> u16 {
        (*self & 0xFFFF) as u16
    }

    fn signed_hiword(&self) -> i16 {
        ((*self >> 16) & 0xFFFF) as i16
    }

    fn signed_loword(&self) -> i16 {
        (*self & 0xFFFF) as i16
    }
}

impl HiLoWord for LPARAM {
    fn hiword(&self) -> u16 {
        ((*self >> 16) & 0xFFFF) as u16
    }

    fn loword(&self) -> u16 {
        (*self & 0xFFFF) as u16
    }

    fn signed_hiword(&self) -> i16 {
        ((*self >> 16) & 0xFFFF) as i16
    }

    fn signed_loword(&self) -> i16 {
        (*self & 0xFFFF) as i16
    }
}

pub(crate) unsafe fn get_window_long(hwnd: HWND, nindex: i32) -> isize {
    #[cfg(target_pointer_width = "64")]
    unsafe {
        GetWindowLongPtrW(hwnd, nindex)
    }
    #[cfg(target_pointer_width = "32")]
    unsafe {
        GetWindowLongW(hwnd, nindex) as isize
    }
}

pub(crate) unsafe fn set_window_long(hwnd: HWND, nindex: i32, dwnewlong: isize) -> isize {
    #[cfg(target_pointer_width = "64")]
    unsafe {
        SetWindowLongPtrW(hwnd, nindex, dwnewlong)
    }
    #[cfg(target_pointer_width = "32")]
    unsafe {
        SetWindowLongW(hwnd, nindex, dwnewlong as i32) as isize
    }
}

pub(crate) fn windows_credentials_target_name(url: &str) -> String {
    format!("zed:url={}", url)
}

pub(crate) fn load_cursor(style: CursorStyle) -> Option<HCURSOR> {
    static ARROW: OnceLock<SafeCursor> = OnceLock::new();
    static IBEAM: OnceLock<SafeCursor> = OnceLock::new();
    static CROSS: OnceLock<SafeCursor> = OnceLock::new();
    static HAND: OnceLock<SafeCursor> = OnceLock::new();
    static SIZEWE: OnceLock<SafeCursor> = OnceLock::new();
    static SIZENS: OnceLock<SafeCursor> = OnceLock::new();
    static SIZENWSE: OnceLock<SafeCursor> = OnceLock::new();
    static SIZENESW: OnceLock<SafeCursor> = OnceLock::new();
    static NO: OnceLock<SafeCursor> = OnceLock::new();
    let (lock, name) = match style {
        CursorStyle::IBeam | CursorStyle::IBeamCursorForVerticalLayout => (&IBEAM, IDC_IBEAM),
        CursorStyle::Crosshair => (&CROSS, IDC_CROSS),
        CursorStyle::PointingHand | CursorStyle::DragLink => (&HAND, IDC_HAND),
        CursorStyle::ResizeLeft
        | CursorStyle::ResizeRight
        | CursorStyle::ResizeLeftRight
        | CursorStyle::ResizeColumn => (&SIZEWE, IDC_SIZEWE),
        CursorStyle::ResizeUp
        | CursorStyle::ResizeDown
        | CursorStyle::ResizeUpDown
        | CursorStyle::ResizeRow => (&SIZENS, IDC_SIZENS),
        CursorStyle::ResizeUpLeftDownRight => (&SIZENWSE, IDC_SIZENWSE),
        CursorStyle::ResizeUpRightDownLeft => (&SIZENESW, IDC_SIZENESW),
        CursorStyle::ResizeUpLeft | CursorStyle::ResizeDownRight => (&SIZENWSE, IDC_SIZENWSE),
        CursorStyle::ResizeUpRight | CursorStyle::ResizeDownLeft => (&SIZENESW, IDC_SIZENESW),
        CursorStyle::OperationNotAllowed => (&NO, IDC_NO),
        _ => (&ARROW, IDC_ARROW),
    };
    Some(
        *(*lock.get_or_init(|| {
            unsafe {
                crate::non_null_handle(LoadImageW(
                    None,
                    windows_core::PCWSTR(name.as_ptr().cast()),
                    IMAGE_CURSOR as u32,
                    0,
                    0,
                    (LR_DEFAULTSIZE | LR_SHARED) as u32,
                ))
            }
            .log_err()
            .unwrap_or_default()
            .cast::<HICON__>()
            .into()
        })),
    )
}

/// This function is used to configure the dark mode for the window built-in title bar.
pub(crate) fn configure_dwm_dark_mode(hwnd: HWND, appearance: WindowAppearance) {
    let dark_mode_enabled: BOOL = match appearance {
        WindowAppearance::Dark | WindowAppearance::VibrantDark => true.into(),
        WindowAppearance::Light | WindowAppearance::VibrantLight => false.into(),
    };
    unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            &dark_mode_enabled as *const _ as _,
            std::mem::size_of::<BOOL>() as u32,
        )
        .ok()
        .log_err();
    }
}

#[inline]
pub(crate) fn logical_point(x: f32, y: f32, scale_factor: f32) -> Point<Pixels> {
    Point {
        x: px(x / scale_factor),
        y: px(y / scale_factor),
    }
}

// https://learn.microsoft.com/en-us/windows/apps/desktop/modernize/apply-windows-themes
#[inline]
pub(crate) fn system_appearance() -> Result<WindowAppearance> {
    let ui_settings = UISettings::new()?;
    let foreground_color = ui_settings.GetColorValue(UIColorType::Foreground)?;
    // If the foreground is light, then is_color_light will evaluate to true,
    // meaning Dark mode is enabled.
    if is_color_light(&foreground_color) {
        Ok(WindowAppearance::Dark)
    } else {
        Ok(WindowAppearance::Light)
    }
}

#[inline(always)]
fn is_color_light(color: &Color) -> bool {
    ((5 * color.G as u32) + (2 * color.R as u32) + color.B as u32) > (8 * 128)
}
