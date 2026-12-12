use std::sync::{Arc, OnceLock};

/// 全进程唯一的统一 GPU 设备上下文（`wgpu::Device` / `Queue` 内部为 `Arc` 句柄，克隆零拷贝且共享同一 Metal 设备）。
pub(crate) struct GpuCore {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
}

static GPU_CORE: OnceLock<Option<GpuCore>> = OnceLock::new();

/// 获取全进程唯一的 `wgpu::Device + Queue`（`Limits::default()`，同时开启 Compute + Storage + 3D 纹理能力）。
pub(crate) fn gpu_core() -> Option<&'static GpuCore> {
    GPU_CORE
        .get_or_init(|| {
            let instance = wgpu::Instance::default();
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                }))
                .ok()?;
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("tutorlang-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                }))
                .ok()?;
            Some(GpuCore { device, queue })
        })
        .as_ref()
}

/// 计算 `COPY_BYTES_PER_ROW_ALIGNMENT` 对齐后的 RGBA8 行字节跨度。
#[allow(dead_code)]
pub(crate) fn aligned_rgba_bpr(width: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    (width * 4).div_ceil(align) * align
}

/// 将已提交拷贝到 `readback` 缓冲的 RGBA8 纹理同步解包为紧凑像素缓冲（供 CDP 截图与测试共用）。
#[allow(dead_code)]
pub(crate) fn map_readback_rgba(
    device: &wgpu::Device,
    readback: &wgpu::Buffer,
    width: u32,
    height: u32,
    padded_bpr: u32,
) -> Option<Arc<[u8]>> {
    let unpadded_bpr = width * 4;
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().ok()?.ok()?;

    let mapped = slice.get_mapped_range();
    let byte_len = (unpadded_bpr * height) as usize;
    let mut pixels = vec![0u8; byte_len];
    if padded_bpr == unpadded_bpr {
        pixels.copy_from_slice(&mapped[..byte_len]);
    } else {
        for row in 0..height as usize {
            let src = row * padded_bpr as usize;
            let dst = row * unpadded_bpr as usize;
            pixels[dst..dst + unpadded_bpr as usize]
                .copy_from_slice(&mapped[src..src + unpadded_bpr as usize]);
        }
    }
    drop(mapped);
    readback.unmap();
    Some(Arc::from(pixels))
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) mod ring {
    use objc2_core_foundation::{CFDictionary, CFNumber, CFRetained, CFString, CFType};
    use objc2_io_surface::{
        IOSurfaceRef, kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow, kIOSurfaceColorSpace,
        kIOSurfaceHeight, kIOSurfacePixelFormat, kIOSurfaceWidth,
    };
    use objc2_metal::{
        MTLDevice, MTLPixelFormat, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
    };

    const BGRA: i32 = 0x4247_5241;
    const SLOTS: usize = 3;

    pub(crate) struct IosurfaceSlot {
        pub(crate) surface: CFRetained<IOSurfaceRef>,
        pub(crate) id: u32,
        _texture: wgpu::Texture,
        pub(crate) view: wgpu::TextureView,
    }

    // SAFETY: IOSurfaceRef 为内核引用计数的线程安全句柄，且 IosurfaceRing 仅在持有 Pool 互斥锁时访问。
    unsafe impl Send for IosurfaceSlot {}

    pub(crate) struct IosurfaceRing {
        pub(crate) width: u32,
        pub(crate) height: u32,
        pub(crate) slots: Vec<IosurfaceSlot>,
        cursor: usize,
        pub(crate) last_key: u64,
        pub(crate) last_id: Option<u32>,
    }

    impl IosurfaceRing {
        pub(crate) fn new(width: u32, height: u32) -> Self {
            Self {
                width,
                height,
                slots: Vec::with_capacity(SLOTS),
                cursor: 0,
                last_key: 0,
                last_id: None,
            }
        }

        pub(crate) fn acquire(&mut self, device: &wgpu::Device) -> Option<usize> {
            // 严格轮转到与上一帧不同的 IOSurfaceID，避免合成器跳过相同句柄导致卡帧。
            if self.slots.len() < SLOTS {
                let slot = make_slot(device, self.width, self.height)?;
                self.slots.push(slot);
                let idx = self.slots.len() - 1;
                self.cursor = (idx + 1) % SLOTS;
                return Some(idx);
            }
            let n = self.slots.len();
            for offset in 0..n {
                let idx = (self.cursor + offset) % n;
                let s = &self.slots[idx];
                if self.last_id != Some(s.id) && !s.surface.is_in_use() {
                    self.cursor = (idx + 1) % n;
                    return Some(idx);
                }
            }
            for offset in 0..n {
                let idx = (self.cursor + offset) % n;
                if self.last_id != Some(self.slots[idx].id) {
                    self.cursor = (idx + 1) % n;
                    return Some(idx);
                }
            }
            let idx = self.cursor % n;
            self.cursor = (idx + 1) % n;
            Some(idx)
        }
    }

    fn make_slot(device: &wgpu::Device, width: u32, height: u32) -> Option<IosurfaceSlot> {
        let surface = make_surface(width, height)?;
        let id = surface.id();
        // SAFETY: 只读获取 Metal 设备包装 IOSurface。
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?;
        let raw = unsafe {
            let desc =
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    MTLPixelFormat::BGRA8Unorm,
                    width as usize,
                    height as usize,
                    false,
                );
            desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
            hal.raw_device()
                .newTextureWithDescriptor_iosurface_plane(&desc, &surface, 0)?
        };
        drop(hal);
        let hal_tex = unsafe {
            wgpu::hal::metal::Device::texture_from_raw(
                raw,
                wgpu::TextureFormat::Bgra8Unorm,
                MTLTextureType::Type2D,
                1,
                1,
                wgpu::hal::CopyExtent {
                    width,
                    height,
                    depth: 1,
                },
            )
        };
        let texture = unsafe {
            device.create_texture_from_hal::<wgpu::hal::api::Metal>(
                hal_tex,
                &wgpu::TextureDescriptor {
                    label: Some("tutorlang-gpu-iosurface"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Bgra8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let view = texture.create_view(&Default::default());
        Some(IosurfaceSlot {
            surface,
            id,
            _texture: texture,
            view,
        })
    }

    fn make_surface(width: u32, height: u32) -> Option<CFRetained<IOSurfaceRef>> {
        let (keys, row): ([&CFString; 5], usize) = unsafe {
            (
                [
                    kIOSurfaceWidth,
                    kIOSurfaceHeight,
                    kIOSurfaceBytesPerElement,
                    kIOSurfaceBytesPerRow,
                    kIOSurfacePixelFormat,
                ],
                IOSurfaceRef::align_property(kIOSurfaceBytesPerRow, width as usize * 4),
            )
        };
        let numbers = [
            CFNumber::new_i64(i64::from(width)),
            CFNumber::new_i64(i64::from(height)),
            CFNumber::new_i32(4),
            CFNumber::new_i64(row as i64),
            CFNumber::new_i32(BGRA),
        ];
        let values: Vec<&CFType> = numbers.iter().map(|n| n.as_ref()).collect();
        let props = CFDictionary::<CFString, CFType>::from_slices(&keys, &values);
        let surface = unsafe { IOSurfaceRef::new(props.as_opaque()) }?;
        let srgb = CFString::from_static_str("kCGColorSpaceSRGB");
        unsafe { surface.set_value(kIOSurfaceColorSpace, srgb.as_ref()) };
        Some(surface)
    }

    /// 按内核 `IOSurfaceID` 只读锁定并拷贝出 `RGBA8` 像素（供运行中 Studio App 的 CDP 截图直接采集实时 2D GPU 画面）。
    pub(crate) fn read_surface_rgba(surface_id: u32) -> Option<(u32, u32, std::sync::Arc<[u8]>)> {
        use objc2_io_surface::IOSurfaceLockOptions;
        let surface = IOSurfaceRef::lookup(surface_id)?;
        let lock_res =
            unsafe { surface.lock(IOSurfaceLockOptions::ReadOnly, std::ptr::null_mut()) };
        if lock_res != 0 {
            return None;
        }
        let w = surface.width();
        let h = surface.height();
        let stride = surface.bytes_per_row();
        let base = surface.base_address().as_ptr() as *const u8;
        let out = if w > 0 && h > 0 && !base.is_null() && stride >= w * 4 {
            let mut rgba = vec![0u8; w * h * 4];
            for y in 0..h {
                // SAFETY: IOSurface 已以 ReadOnly 锁定，行跨度 stride >= w * 4。
                let src_row = unsafe { std::slice::from_raw_parts(base.add(y * stride), w * 4) };
                let dst_row = &mut rgba[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    let o = x * 4;
                    dst_row[o] = src_row[o + 2];
                    dst_row[o + 1] = src_row[o + 1];
                    dst_row[o + 2] = src_row[o];
                    dst_row[o + 3] = src_row[o + 3];
                }
            }
            Some((w as u32, h as u32, std::sync::Arc::from(rgba)))
        } else {
            None
        };
        unsafe {
            let _ = surface.unlock(IOSurfaceLockOptions::ReadOnly, std::ptr::null_mut());
        }
        out
    }
}
