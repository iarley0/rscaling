//! Safe Rust wrapper around the native `libpipewire-0.3` C capture shim (`src/pw_capture.c`).
#![allow(
    unsafe_code,
    reason = "FFI boundary to libpipewire-0.3 C shim in src/pw_capture.c"
)]

use crate::frame::RgbaFrame;

#[cfg(feature = "pipewire-native")]
mod ffi {
    use std::ffi::c_char;

    // SAFETY: Signatures match the C functions compiled from src/pw_capture.c.
    unsafe extern "C" {
        pub fn rscaling_pw_available() -> i32;
        pub fn rscaling_pw_header_version() -> *const c_char;
        pub fn rscaling_pw_start(node_id: u32) -> *mut std::ffi::c_void;
        pub fn rscaling_pw_take_frame(
            cap: *mut std::ffi::c_void,
            out_ptr: *mut *mut u8,
            out_w: *mut u32,
            out_h: *mut u32,
            last_seq: *mut u64,
        ) -> i32;
        pub fn rscaling_pw_free_frame(ptr: *mut u8);
        pub fn rscaling_pw_stop(cap: *mut std::ffi::c_void);
    }
}

/// Report whether the native `libpipewire-0.3` capture shim is linked and initialized.
pub fn pipewire_native_version() -> Option<String> {
    #[cfg(feature = "pipewire-native")]
    {
        // SAFETY: `rscaling_pw_available` uses `pthread_once` internally and takes no pointers.
        let ok = unsafe { ffi::rscaling_pw_available() };
        if ok != 0 {
            // SAFETY: `pw_get_headers_version` returns a static NUL-terminated string literal.
            let ptr = unsafe { ffi::rscaling_pw_header_version() };
            if !ptr.is_null() {
                // SAFETY: `ptr` was checked non-null and points to a static NUL-terminated C string.
                let cstr = unsafe { std::ffi::CStr::from_ptr(ptr) };
                return Some(cstr.to_string_lossy().into_owned());
            }
        }
        None
    }
    #[cfg(not(feature = "pipewire-native"))]
    {
        None
    }
}

/// Live native PipeWire video capture stream for a specific PipeWire `node_id`.
#[derive(Debug)]
pub struct NativePipeWireStream {
    #[cfg(feature = "pipewire-native")]
    handle: *mut std::ffi::c_void,
    #[cfg(feature = "pipewire-native")]
    last_seq: u64,
}

// SAFETY: `rscaling_pw_capture` guards shared frame state with `pthread_mutex_t` and is
// owned exclusively by one `NativePipeWireStream` instance until `Drop`.
unsafe impl Send for NativePipeWireStream {}

impl NativePipeWireStream {
    #[cfg(feature = "pipewire-native")]
    pub fn start(node_id: u32) -> Result<Self, String> {
        // SAFETY: `rscaling_pw_start` returns an owned heap pointer or NULL on failure.
        let handle = unsafe { ffi::rscaling_pw_start(node_id) };
        if handle.is_null() {
            return Err(format!(
                "failed to connect PipeWire stream to node {node_id}"
            ));
        }
        Ok(Self {
            handle,
            last_seq: 0,
        })
    }

    #[cfg(not(feature = "pipewire-native"))]
    pub fn start(_node_id: u32) -> Result<Self, String> {
        Err("built without 'pipewire-native' feature".to_string())
    }

    /// Non-blocking poll for the latest RGBA frame delivered by `libpipewire-0.3`.
    pub fn try_take_frame(&mut self) -> Option<RgbaFrame> {
        #[cfg(feature = "pipewire-native")]
        {
            if self.handle.is_null() {
                return None;
            }
            let mut ptr: *mut u8 = std::ptr::null_mut();
            let mut w: u32 = 0;
            let mut h: u32 = 0;
            // SAFETY: `self.handle` is valid and all out-pointers point to stack locals.
            let ok = unsafe {
                ffi::rscaling_pw_take_frame(
                    self.handle,
                    &mut ptr,
                    &mut w,
                    &mut h,
                    &mut self.last_seq,
                )
            };
            if ok == 0 || ptr.is_null() || w == 0 || h == 0 {
                return None;
            }
            let len = (w as usize)
                .checked_mul(h as usize)
                .and_then(|px| px.checked_mul(4));
            let Some(len) = len else {
                // SAFETY: `ptr` was allocated by `malloc` in `rscaling_pw_take_frame`.
                unsafe { ffi::rscaling_pw_free_frame(ptr) };
                return None;
            };
            // SAFETY: `rscaling_pw_take_frame` allocated and initialized exactly `w * h * 4` bytes at `ptr`.
            let data = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
            // SAFETY: `ptr` was allocated by `malloc` in `rscaling_pw_take_frame` and is no longer referenced.
            unsafe { ffi::rscaling_pw_free_frame(ptr) };
            RgbaFrame::from_raw(w as usize, h as usize, data).ok()
        }
        #[cfg(not(feature = "pipewire-native"))]
        {
            None
        }
    }
}

impl Drop for NativePipeWireStream {
    fn drop(&mut self) {
        #[cfg(feature = "pipewire-native")]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is owned by `self` and destroyed exactly once here.
            unsafe { ffi::rscaling_pw_stop(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
