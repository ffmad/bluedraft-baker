//! Safe Rust wrapper around the Apple Metal shadow-map rasterizer & AO compute shader.
//! Compiled only when `cfg(has_metal_ao)` is set by `build.rs`; falls back transparently
//! to CPU when disabled (`BLUEDRAFT_GPU=0`) or unavailable.
#![allow(unsafe_code)]

use crate::raster::AoSample;
use glam::Vec3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetalView {
    pub axis: [f32; 3],
    pub _pad0: f32,
    pub u: [f32; 3],
    pub _pad1: f32,
    pub v: [f32; 3],
    pub _pad2: f32,
}

#[cfg(has_metal_ao)]
mod imp {
    use super::*;
    use std::ffi::c_int;
    use std::ops::{Deref, DerefMut};

    #[repr(C)]
    struct BdMetalShadowSet {
        _private: [u8; 0],
    }
    #[repr(C)]
    struct BdMetalAoBuf {
        _private: [u8; 0],
    }

    extern "C" {
        fn bd_metal_ao_warmup_async();
        fn bd_metal_ao_available() -> c_int;
        fn bd_metal_ao_buf_alloc(
            count: usize,
            out_ptr: *mut *mut AoSample,
        ) -> *mut BdMetalAoBuf;
        fn bd_metal_ao_buf_free(buf: *mut BdMetalAoBuf);
        fn bd_metal_shadows_build(
            points_xyz: *const f32,
            point_count: usize,
            indices: *const u32,
            face_count: usize,
            views: *const MetalView,
            view_count: u32,
            center: *const f32,
            radius: f32,
            n: u32,
            scale: f32,
        ) -> *mut BdMetalShadowSet;
        fn bd_metal_shadows_free(set: *mut BdMetalShadowSet);
        fn bd_metal_shadows_shade_buf(
            set: *const BdMetalShadowSet,
            buf: *mut BdMetalAoBuf,
            sample_count: usize,
            active_indices: *const u32,
            active_count: usize,
            ground: c_int,
        ) -> c_int;
        fn bd_metal_shadows_shade(
            set: *const BdMetalShadowSet,
            samples: *mut AoSample,
            sample_count: usize,
            active_indices: *const u32,
            active_count: usize,
            ground: c_int,
        ) -> c_int;
    }

    enum AoBufferInner {
        Metal {
            handle: *mut BdMetalAoBuf,
            ptr: *mut AoSample,
            len: usize,
        },
        Cpu(Vec<AoSample>),
    }

    /// Unified-Memory-backed `AoSample` buffer when Metal is enabled (zero-copy GPU AO),
    /// falling back transparently to a standard `Vec<AoSample>` when CPU-only.
    pub struct AoBuffer(AoBufferInner);

    unsafe impl Send for AoBuffer {}
    unsafe impl Sync for AoBuffer {}

    impl Drop for AoBuffer {
        fn drop(&mut self) {
            if let AoBufferInner::Metal { handle, .. } = &mut self.0 {
                if !handle.is_null() {
                    unsafe { bd_metal_ao_buf_free(*handle) };
                    *handle = std::ptr::null_mut();
                }
            }
        }
    }

    impl AoBuffer {
        pub fn new(len: usize) -> Self {
            if len > 0 && gpu_enabled() {
                let mut ptr = std::ptr::null_mut();
                let handle = unsafe { bd_metal_ao_buf_alloc(len, &mut ptr) };
                if !handle.is_null() && !ptr.is_null() {
                    return Self(AoBufferInner::Metal { handle, ptr, len });
                }
            }
            Self(AoBufferInner::Cpu(vec![
                AoSample {
                    p: Vec3::ZERO,
                    ao: 1.0,
                    n: Vec3::Y,
                    grime: 0.0,
                };
                len
            ]))
        }
    }

    impl Deref for AoBuffer {
        type Target = [AoSample];
        #[inline]
        fn deref(&self) -> &[AoSample] {
            match &self.0 {
                AoBufferInner::Metal { ptr, len, .. } => unsafe {
                    std::slice::from_raw_parts(*ptr, *len)
                },
                AoBufferInner::Cpu(v) => v,
            }
        }
    }

    impl DerefMut for AoBuffer {
        #[inline]
        fn deref_mut(&mut self) -> &mut [AoSample] {
            match &mut self.0 {
                AoBufferInner::Metal { ptr, len, .. } => unsafe {
                    std::slice::from_raw_parts_mut(*ptr, *len)
                },
                AoBufferInner::Cpu(v) => v,
            }
        }
    }

    pub struct MetalShadows {
        ptr: *mut BdMetalShadowSet,
    }

    // Metal texture/buffer handles are immutable after build and only read in compute passes.
    unsafe impl Send for MetalShadows {}
    unsafe impl Sync for MetalShadows {}

    impl Drop for MetalShadows {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { bd_metal_shadows_free(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    fn env_gpu_disabled() -> bool {
        if let Ok(v) = std::env::var("BLUEDRAFT_GPU") {
            let s = v.trim();
            if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") {
                return true;
            }
        }
        false
    }

    pub fn warmup_async() {
        if !env_gpu_disabled() {
            unsafe { bd_metal_ao_warmup_async() };
        }
    }

    pub fn gpu_enabled() -> bool {
        if env_gpu_disabled() {
            return false;
        }
        unsafe { bd_metal_ao_available() != 0 }
    }

    impl MetalShadows {
        pub fn build(
            points: &[Vec3],
            indices: &[u32],
            views: &[MetalView],
            center: Vec3,
            radius: f32,
            n: usize,
            scale: f32,
        ) -> Option<Self> {
            if !gpu_enabled() || views.is_empty() || n < 4 || !(radius > 0.0) {
                return None;
            }
            let face_count = indices.len() / 3;
            let pts_ptr = if points.is_empty() {
                std::ptr::null()
            } else {
                points.as_ptr().cast::<f32>()
            };
            let idx_ptr = if face_count == 0 {
                std::ptr::null()
            } else {
                indices.as_ptr()
            };
            let c = center.to_array();
            let ptr = unsafe {
                bd_metal_shadows_build(
                    pts_ptr,
                    points.len(),
                    idx_ptr,
                    face_count,
                    views.as_ptr(),
                    views.len() as u32,
                    c.as_ptr(),
                    radius,
                    n as u32,
                    scale,
                )
            };
            (!ptr.is_null()).then_some(Self { ptr })
        }

        pub fn shade_buf(
            &self,
            buf: &mut AoBuffer,
            active_indices: Option<&[u32]>,
            ground: bool,
        ) -> bool {
            match &mut buf.0 {
                AoBufferInner::Metal { handle, len, .. } => {
                    let (idx_ptr, idx_len) = match active_indices {
                        Some(a) => (a.as_ptr(), a.len()),
                        None => (std::ptr::null(), 0),
                    };
                    let rc = unsafe {
                        bd_metal_shadows_shade_buf(
                            self.ptr,
                            *handle,
                            *len,
                            idx_ptr,
                            idx_len,
                            i32::from(ground),
                        )
                    };
                    rc == 0
                }
                AoBufferInner::Cpu(v) => self.shade(v, active_indices, ground),
            }
        }

        pub fn shade(
            &self,
            samples: &mut [AoSample],
            active_indices: Option<&[u32]>,
            ground: bool,
        ) -> bool {
            let (idx_ptr, idx_len) = match active_indices {
                Some(a) => (a.as_ptr(), a.len()),
                None => (std::ptr::null(), 0),
            };
            let rc = unsafe {
                bd_metal_shadows_shade(
                    self.ptr,
                    samples.as_mut_ptr(),
                    samples.len(),
                    idx_ptr,
                    idx_len,
                    i32::from(ground),
                )
            };
            rc == 0
        }
    }
}

#[cfg(not(has_metal_ao))]
mod imp {
    use super::*;
    use std::ops::{Deref, DerefMut};

    pub struct AoBuffer(Vec<AoSample>);

    impl AoBuffer {
        pub fn new(len: usize) -> Self {
            Self(vec![
                AoSample {
                    p: Vec3::ZERO,
                    ao: 1.0,
                    n: Vec3::Y,
                    grime: 0.0,
                };
                len
            ])
        }
    }

    impl Deref for AoBuffer {
        type Target = [AoSample];
        #[inline]
        fn deref(&self) -> &[AoSample] {
            &self.0
        }
    }

    impl DerefMut for AoBuffer {
        #[inline]
        fn deref_mut(&mut self) -> &mut [AoSample] {
            &mut self.0
        }
    }

    pub struct MetalShadows;

    pub fn warmup_async() {}

    pub fn gpu_enabled() -> bool {
        false
    }

    impl MetalShadows {
        pub fn build(
            _points: &[Vec3],
            _indices: &[u32],
            _views: &[MetalView],
            _center: Vec3,
            _radius: f32,
            _n: usize,
            _scale: f32,
        ) -> Option<Self> {
            None
        }
        pub fn shade_buf(
            &self,
            _buf: &mut AoBuffer,
            _active_indices: Option<&[u32]>,
            _ground: bool,
        ) -> bool {
            false
        }
        pub fn shade(
            &self,
            _samples: &mut [AoSample],
            _active_indices: Option<&[u32]>,
            _ground: bool,
        ) -> bool {
            false
        }
    }
}

pub use imp::{gpu_enabled, warmup_async, AoBuffer, MetalShadows};
