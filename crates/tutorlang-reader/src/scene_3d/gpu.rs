use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
use tutorlang::SpatialProjection;
use wgpu::util::DeviceExt;

use super::mesh_builder::{DynamicSim3D, GpuMesh, Math3DVertex, SimCylInstance, SimSphereInstance};

const DEPTH_PEEL_PASSES: u32 = 6;
const FRAME_CACHE_CAPACITY: usize = 16;

/// 3D 体积纹理来源：支持静态/程序化借用 `VolumeField3D`、3D `sc.field_state` 实时体数据以及 GPU 零拷贝 `TextureView`。
#[derive(Clone)]
pub enum VolumeSource<'a> {
    Cpu(&'a tutorlang::VolumeField3D),
    CpuOwned(tutorlang::VolumeField3D),
    #[allow(dead_code)]
    Gpu {
        view: Arc<wgpu::TextureView>,
        frame_hash: u64,
        opacity: f64,
        emission_scale: f64,
        cmap: String,
        diverging: bool,
        dual_channel: bool,
    },
}

impl<'a> VolumeSource<'a> {
    #[inline]
    fn as_cpu(&self) -> Option<&tutorlang::VolumeField3D> {
        match self {
            VolumeSource::Cpu(v) => Some(v),
            VolumeSource::CpuOwned(v) => Some(v),
            VolumeSource::Gpu { .. } => None,
        }
    }
}

/// 传入 3D GPU 渲染器的体积场与光学描述（静态 3D 场与动态 3D `sc.field_state` 共用同一通道）。
#[derive(Clone)]
pub struct VolumeRenderInput<'a> {
    pub source: VolumeSource<'a>,
    pub display_min: [f32; 3],
    pub display_max: [f32; 3],
    pub light_dir: [f32; 3],
}

impl<'a> VolumeRenderInput<'a> {
    fn opacity(&self) -> f64 {
        if let Some(v) = self.source.as_cpu() {
            v.opacity
        } else if let VolumeSource::Gpu { opacity, .. } = &self.source {
            *opacity
        } else {
            1.0
        }
    }
    fn emission_scale(&self) -> f64 {
        if let Some(v) = self.source.as_cpu() {
            v.emission_scale
        } else if let VolumeSource::Gpu { emission_scale, .. } = &self.source {
            *emission_scale
        } else {
            1.0
        }
    }
    fn cmap(&self) -> &str {
        if let Some(v) = self.source.as_cpu() {
            &v.cmap
        } else if let VolumeSource::Gpu { cmap, .. } = &self.source {
            cmap
        } else {
            "viridis"
        }
    }
    fn diverging(&self) -> bool {
        if let Some(v) = self.source.as_cpu() {
            v.diverging
        } else if let VolumeSource::Gpu { diverging, .. } = &self.source {
            *diverging
        } else {
            false
        }
    }
    fn dual_channel(&self) -> bool {
        if let Some(v) = self.source.as_cpu() {
            v.dual_channel
        } else if let VolumeSource::Gpu { dual_channel, .. } = &self.source {
            *dual_channel
        } else {
            false
        }
    }
    fn content_hash(&self) -> u64 {
        if let Some(v) = self.source.as_cpu() {
            v.content_hash
        } else if let VolumeSource::Gpu { frame_hash, .. } = &self.source {
            *frame_hash
        } else {
            0
        }
    }
}

/// 传入 3D GPU 渲染器的零拷贝 3D 软光斑粒子缓冲（Phase 3 `Matter3DGpuEngine` 直连）。
#[derive(Clone)]
pub struct SpriteRenderInput {
    pub buf: Arc<wgpu::Buffer>,
    pub count: u32,
    pub world_id: u64,
    pub frame_hash: u64,
    pub opacity: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpriteUniforms {
    view_proj: [[f32; 4]; 4],
    cam_right_scale: [f32; 4],
    cam_up_opacity: [f32; 4],
    world_center_dark: [f32; 4],
    axis_scale_pad: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolumeUniforms {
    cam_origin: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    vol_min: [f32; 4],
    vol_max: [f32; 4],
    opt: [f32; 4],
    light_dir: [f32; 4],
    bg_lin: [f32; 4],
}

fn cmap_name_to_id(cmap: &str) -> f32 {
    match cmap {
        "viridis" => 0.0,
        "coolwarm" | "pressure" => 1.0,
        "magma" => 2.0,
        "electric" => 4.0,
        _ => 3.0,
    }
}

/// 仅在启用 3D 体积渲染、3D GPU 软光斑或暗场 HDR/Bloom 时按需创建的线性浮点累积目标（白底数学课零显存开销）。
struct HdrTargets {
    _accum_hdr_tex: wgpu::Texture,
    accum_hdr_view: wgpu::TextureView,
    depth_first_tex: wgpu::Texture,
    depth_first_view: wgpu::TextureView,
    vol_uniform_bufs: [wgpu::Buffer; DEPTH_PEEL_PASSES as usize],
    resolve_uniform_buf: wgpu::Buffer,
    sprite_uniform_buf: wgpu::Buffer,
    resolve_bg: wgpu::BindGroup,
    under_vol_bgs: Option<(u64, [wgpu::BindGroup; DEPTH_PEEL_PASSES as usize])>,
    sprite_bg: Option<(u64, wgpu::BindGroup)>,
}

static NEXT_VOL_VIEW_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FieldEvalUniforms {
    dims: [u32; 4],
    bmin: [f32; 4],
    bmax: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FieldPackUniforms {
    dims_flags: [u32; 4],
    explicit_rng: [f32; 4],
}

fn f32_to_ord_u32(v: f32) -> u32 {
    let b = v.to_bits();
    let mask = if (b & 0x8000_0000) != 0 {
        0xFFFF_FFFF
    } else {
        0x8000_0000
    };
    b ^ mask
}

/// GPU 3D 连续场计算常驻工作缓冲（按网格尺寸复用，拖滑块改形态 0 显存分配、0 BindGroup 重建）。
struct GpuFieldScratch {
    nx: u32,
    ny: u32,
    nz: u32,
    eval_uni_buf: wgpu::Buffer,
    pack_uni_buf: wgpu::Buffer,
    consts_buf: wgpu::Buffer,
    consts_cap: usize,
    _raw_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    _storage_view: wgpu::TextureView,
    eval_bg: wgpu::BindGroup,
    pack_bg: wgpu::BindGroup,
}

/// 按 `content_hash` 常驻 GPU 的 3D 体积纹理（旋转视角与光学滑块 0 字节上传；形态滑块原地 GPU Compute 刷新）。
struct PersistentVolume {
    hash: u64,
    view_id: u64,
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    gpu_scratch: Option<GpuFieldScratch>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    box_min: [f32; 4],
    box_max: [f32; 4],
    camera_and_pass: [f32; 4],
}

struct CachedFrame {
    key: u64,
    width: u32,
    height: u32,
    pixels: Arc<[u8]>,
}

/// 仅 CPU 回读离屏路径需要的累积纹理与只读回传缓冲（IOSurface 零拷贝路径按需跳过，节省约 20MB 显存）。
struct ReadbackTargets {
    width: u32,
    height: u32,
    padded_bpr: u32,
    accum_tex: wgpu::Texture,
    accum_view: wgpu::TextureView,
    readback: wgpu::Buffer,
}

/// 按内部超采样尺寸 `(width, height)` 常驻复用的 GPU 离屏目标与绑定组（旋转视角零纹理/零缓冲/零 BindGroup 分配）。
struct PersistentTargets {
    width: u32,
    height: u32,
    _peel_tex: wgpu::Texture,
    peel_view: wgpu::TextureView,
    depth_a: wgpu::Texture,
    _depth_b: wgpu::Texture,
    depth_views: [wgpu::TextureView; 2],
    depth_front: wgpu::Texture,
    depth_front_view: wgpu::TextureView,
    _ssaa_accum_tex: wgpu::Texture,
    ssaa_accum_view: wgpu::TextureView,
    ssaa_resolve_bg: wgpu::BindGroup,
    uniform_bufs: [wgpu::Buffer; DEPTH_PEEL_PASSES as usize],
    peel_bgs: [wgpu::BindGroup; DEPTH_PEEL_PASSES as usize],
    under_bg: wgpu::BindGroup,
    hidden_bg: wgpu::BindGroup,
    readback: Option<ReadbackTargets>,
    hdr: Option<HdrTargets>,
}

/// 按 `mesh.hash` 常驻 GPU 的顶点/索引缓冲（旋转视角 0 字节顶点上传）。
struct PersistentMesh {
    hash: u64,
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    hidden_vb: Option<wgpu::Buffer>,
    hidden_ib: Option<wgpu::Buffer>,
    hidden_index_count: u32,
}

/// 可复用动态仿真 GPU 缓冲（仅按需扩容，每帧 `write_buffer` 零重建开销）。
struct DynamicSimBuffers {
    dyn_vb: Option<(wgpu::Buffer, usize)>,
    dyn_ib: Option<(wgpu::Buffer, usize)>,
    dyn_index_count: u32,
    sphere_vb: Option<(wgpu::Buffer, usize)>,
    sphere_count: u32,
    cyl_vb: Option<(wgpu::Buffer, usize)>,
    cyl_count: u32,
    last_hash: u64,
}

impl Default for DynamicSimBuffers {
    fn default() -> Self {
        Self {
            dyn_vb: None,
            dyn_ib: None,
            dyn_index_count: 0,
            sphere_vb: None,
            sphere_count: 0,
            cyl_vb: None,
            cyl_count: 0,
            last_hash: 0,
        }
    }
}

struct GpuPool {
    targets: Option<PersistentTargets>,
    mesh: Option<PersistentMesh>,
    volume: Option<PersistentVolume>,
    sim_bufs: DynamicSimBuffers,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    iosurface_lru_tick: u64,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    iosurfaces: HashMap<String, (u64, macos_iosurface::IosurfaceRing)>,
}

struct Math3DGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    peel_pipeline: wgpu::RenderPipeline,
    sphere_peel_pipeline: wgpu::RenderPipeline,
    cyl_peel_pipeline: wgpu::RenderPipeline,
    unit_sphere_vb: wgpu::Buffer,
    unit_sphere_ib: wgpu::Buffer,
    unit_sphere_indices: u32,
    unit_cyl_vb: wgpu::Buffer,
    unit_cyl_ib: wgpu::Buffer,
    unit_cyl_indices: u32,
    peel_bgl: wgpu::BindGroupLayout,
    nearest_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    under_pipeline: wgpu::RenderPipeline,
    under_bgl: wgpu::BindGroupLayout,
    ssaa_resolve_bgl: wgpu::BindGroupLayout,
    ssaa_resolve_pipeline: wgpu::RenderPipeline,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    ssaa_resolve_bgra_pipeline: wgpu::RenderPipeline,
    hidden_bgl: wgpu::BindGroupLayout,
    hidden_edge_pipeline: wgpu::RenderPipeline,
    hidden_edge_hdr_pipeline: wgpu::RenderPipeline,
    under_vol_bgl: wgpu::BindGroupLayout,
    under_vol_pipeline: wgpu::RenderPipeline,
    resolve_bgl: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::RenderPipeline,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    resolve_bgra_pipeline: wgpu::RenderPipeline,
    sprite_bgl: wgpu::BindGroupLayout,
    sprite_pipeline: wgpu::RenderPipeline,
    field_eval_bgl: wgpu::BindGroupLayout,
    field_eval_pl: wgpu::PipelineLayout,
    field_pack_bgl: wgpu::BindGroupLayout,
    field_pack_pipeline: wgpu::ComputePipeline,
    field_eval_cache: Mutex<HashMap<u64, Arc<wgpu::ComputePipeline>>>,
    _dummy_vol_tex: wgpu::Texture,
    dummy_vol_view: wgpu::TextureView,
    pool: Mutex<GpuPool>,
    cache: Mutex<Vec<CachedFrame>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UnitGeomVert {
    pos: [f32; 3],
    normal: [f32; 3],
}

fn build_unit_sphere_geom(stacks: usize, slices: usize) -> (Vec<UnitGeomVert>, Vec<u32>) {
    let mut verts = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    for i in 0..=stacks {
        let phi = std::f32::consts::PI * (i as f32 / stacks as f32);
        let (sp, cp) = phi.sin_cos();
        for j in 0..=slices {
            let theta = std::f32::consts::TAU * (j as f32 / slices as f32);
            let nx = sp * theta.cos();
            let ny = sp * theta.sin();
            let nz = cp;
            verts.push(UnitGeomVert {
                pos: [nx, ny, nz],
                normal: [nx, ny, nz],
            });
        }
    }
    let stride = (slices + 1) as u32;
    for i in 0..stacks as u32 {
        for j in 0..slices as u32 {
            let a = i * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    (verts, indices)
}

fn build_unit_cyl_geom(sides: usize) -> (Vec<UnitGeomVert>, Vec<u32>) {
    let mut verts = Vec::with_capacity((sides + 1) * 2);
    let mut indices = Vec::with_capacity(sides * 6);
    for j in 0..=sides {
        let theta = std::f32::consts::TAU * (j as f32 / sides as f32);
        let (s, c) = theta.sin_cos();
        verts.push(UnitGeomVert {
            pos: [c, s, 0.0],
            normal: [c, s, 0.0],
        });
        verts.push(UnitGeomVert {
            pos: [c, s, 1.0],
            normal: [c, s, 0.0],
        });
    }
    for j in 0..sides as u32 {
        let a = j * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        // 外法向逆时针 CCW（配合 Face::Back 剔除内壁，节省一半 Depth Peeling 通道）
        indices.extend_from_slice(&[a, c, b, c, d, b]);
    }
    (verts, indices)
}

static GPU_INSTANCE: OnceLock<Option<Math3DGpu>> = OnceLock::new();

fn gpu() -> Option<&'static Math3DGpu> {
    GPU_INSTANCE.get_or_init(Math3DGpu::init).as_ref()
}

impl Math3DGpu {
    fn init() -> Option<Self> {
        let core = crate::gpu_surface::gpu_core()?;
        let device = core.device.clone();
        let queue = core.queue.clone();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("math3d.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("math3d.wgsl").into()),
        });

        let peel_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-peel-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("math3d-nearest-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let peel_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-peel-layout"),
            bind_group_layouts: &[Some(&peel_bgl)],
            immediate_size: 0,
        });

        let peel_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("math3d-peel-pipeline"),
            layout: Some(&peel_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Math3DVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 24,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x4,
                        },
                    ],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_peel"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            // 静态曲面/平面/波面为双面开放网格，保留 cull_mode: None；闭合球/圆柱管线单独开启 Face::Back
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let sphere_peel_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("math3d-sphere-peel-pipeline"),
            layout: Some(&peel_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_instanced_sphere"),
                compilation_options: Default::default(),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<UnitGeomVert>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 0,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 12,
                                shader_location: 1,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                        ],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<SimSphereInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 3,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 16,
                                shader_location: 4,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                        ],
                    },
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_peel"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cyl_peel_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("math3d-cyl-peel-pipeline"),
            layout: Some(&peel_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_instanced_cyl"),
                compilation_options: Default::default(),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<UnitGeomVert>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 0,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 12,
                                shader_location: 1,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                        ],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<SimCylInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 3,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 16,
                                shader_location: 4,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                            wgpu::VertexAttribute {
                                offset: 32,
                                shader_location: 5,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                        ],
                    },
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_peel"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let (sp_v, sp_i) = build_unit_sphere_geom(10, 16);
        let unit_sphere_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("math3d-unit-sphere-vb"),
            contents: bytemuck::cast_slice(&sp_v),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let unit_sphere_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("math3d-unit-sphere-ib"),
            contents: bytemuck::cast_slice(&sp_i),
            usage: wgpu::BufferUsages::INDEX,
        });
        let unit_sphere_indices = sp_i.len() as u32;

        let (cy_v, cy_i) = build_unit_cyl_geom(10);
        let unit_cyl_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("math3d-unit-cyl-vb"),
            contents: bytemuck::cast_slice(&cy_v),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let unit_cyl_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("math3d-unit-cyl-ib"),
            contents: bytemuck::cast_slice(&cy_i),
            usage: wgpu::BufferUsages::INDEX,
        });
        let unit_cyl_indices = cy_i.len() as u32;

        let under_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-under-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });

        let under_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-under-layout"),
            bind_group_layouts: &[Some(&under_bgl)],
            immediate_size: 0,
        });

        // 前到后 Under 混合：dst = dst + (1 - dst.a) * src（src 为预乘 RGBA）
        let under_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let make_under_pipeline = |format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("math3d-under-pipeline"),
                layout: Some(&under_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_under_composite"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(under_blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let under_pipeline = make_under_pipeline(wgpu::TextureFormat::Rgba8Unorm);

        // 统一 3D 体积渲染 + 暗场 HDR Bloom 着色器（独立模块，零侵入 math3d.wgsl WebGL 2 转译）
        let vol_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume3d.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("volume3d.wgsl").into()),
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("math3d-linear-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let under_vol_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-under-vol-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let under_vol_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-under-vol-layout"),
            bind_group_layouts: &[Some(&under_vol_bgl)],
            immediate_size: 0,
        });
        let under_vol_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("math3d-under-vol-pipeline"),
            layout: Some(&under_vol_layout),
            vertex: wgpu::VertexState {
                module: &vol_shader,
                entry_point: Some("vs_fullscreen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &vol_shader,
                entry_point: Some("fs_under_volume"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(under_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-resolve-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-resolve-layout"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });
        let make_resolve_pipeline = |format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("math3d-resolve-pipeline"),
                layout: Some(&resolve_layout),
                vertex: wgpu::VertexState {
                    module: &vol_shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &vol_shader,
                    entry_point: Some("fs_resolve_hdr"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let resolve_pipeline = make_resolve_pipeline(wgpu::TextureFormat::Rgba8Unorm);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let resolve_bgra_pipeline = make_resolve_pipeline(wgpu::TextureFormat::Bgra8Unorm);

        // Phase 3：零拷贝 3D GPU 软光斑精灵管线（Additive 线性 HDR 叠加到 accum_hdr + pass 0 深度遮挡）
        let sprite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-sprite-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let sprite_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-sprite-layout"),
            bind_group_layouts: &[Some(&sprite_bgl)],
            immediate_size: 0,
        });
        let sprite_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let sprite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("math3d-sprite-3d-pipeline"),
            layout: Some(&sprite_layout),
            vertex: wgpu::VertexState {
                module: &vol_shader,
                entry_point: Some("vs_sprite_3d"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &vol_shader,
                entry_point: Some("fs_sprite_3d"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(sprite_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 出版级矢量质感：2× 旋转网格超采样（RGSS）降采样 Resolve 管线
        let ssaa_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-ssaa-resolve-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let ssaa_resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-ssaa-resolve-layout"),
            bind_group_layouts: &[Some(&ssaa_resolve_bgl)],
            immediate_size: 0,
        });
        let make_ssaa_resolve_pipeline = |format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("math3d-ssaa-resolve-pipeline"),
                layout: Some(&ssaa_resolve_layout),
                vertex: wgpu::VertexState {
                    module: &vol_shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &vol_shader,
                    entry_point: Some("fs_resolve_ssaa"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let ssaa_resolve_pipeline = make_ssaa_resolve_pipeline(wgpu::TextureFormat::Rgba8Unorm);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let ssaa_resolve_bgra_pipeline =
            make_ssaa_resolve_pipeline(wgpu::TextureFormat::Bgra8Unorm);

        // 立体几何自动被遮挡虚线管线（Depth Compare = Greater，仅在实体背后渲染教材虚线）
        let hidden_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-hidden-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let hidden_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-hidden-layout"),
            bind_group_layouts: &[Some(&hidden_bgl)],
            immediate_size: 0,
        });
        let make_hidden_pipeline = |format: wgpu::TextureFormat, fs_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("math3d-hidden-edge-pipeline"),
                layout: Some(&hidden_layout),
                vertex: wgpu::VertexState {
                    module: &vol_shader,
                    entry_point: Some("vs_hidden_edge"),
                    compilation_options: Default::default(),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Math3DVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                offset: 0,
                                shader_location: 0,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 12,
                                shader_location: 1,
                                format: wgpu::VertexFormat::Float32x3,
                            },
                            wgpu::VertexAttribute {
                                offset: 24,
                                shader_location: 2,
                                format: wgpu::VertexFormat::Float32x4,
                            },
                        ],
                    }],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &vol_shader,
                    entry_point: Some(fs_entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    // 负向微偏置拉近测试深度，杜绝前景可见实棱因浮点误差误触发虚线重影
                    bias: wgpu::DepthBiasState {
                        constant: -8,
                        slope_scale: -2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let hidden_edge_pipeline =
            make_hidden_pipeline(wgpu::TextureFormat::Rgba8Unorm, "fs_hidden_edge");
        let hidden_edge_hdr_pipeline =
            make_hidden_pipeline(wgpu::TextureFormat::Rgba16Float, "fs_hidden_edge_hdr");

        let field_eval_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-field-eval-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let field_eval_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-field-eval-pl"),
            bind_group_layouts: &[Some(&field_eval_bgl)],
            immediate_size: 0,
        });
        let field_pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("math3d-field-pack-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
            ],
        });
        let field_pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("math3d-field-pack-pl"),
            bind_group_layouts: &[Some(&field_pack_bgl)],
            immediate_size: 0,
        });
        let field_pack_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("math3d-field-pack-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("volume3d_pack.wgsl").into()),
        });
        let field_pack_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("math3d-field-pack-cp"),
                layout: Some(&field_pack_pl),
                module: &field_pack_shader,
                entry_point: Some("cs_pack"),
                compilation_options: Default::default(),
                cache: None,
            });

        let dummy_vol_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("math3d-dummy-vol3d"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_vol_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let dummy_vol_view = dummy_vol_tex.create_view(&Default::default());

        Some(Self {
            device,
            queue,
            peel_pipeline,
            sphere_peel_pipeline,
            cyl_peel_pipeline,
            unit_sphere_vb,
            unit_sphere_ib,
            unit_sphere_indices,
            unit_cyl_vb,
            unit_cyl_ib,
            unit_cyl_indices,
            peel_bgl,
            nearest_sampler,
            linear_sampler,
            under_pipeline,
            under_bgl,
            ssaa_resolve_bgl,
            ssaa_resolve_pipeline,
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            ssaa_resolve_bgra_pipeline,
            hidden_bgl,
            hidden_edge_pipeline,
            hidden_edge_hdr_pipeline,
            under_vol_bgl,
            under_vol_pipeline,
            resolve_bgl,
            resolve_pipeline,
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            resolve_bgra_pipeline,
            sprite_bgl,
            sprite_pipeline,
            field_eval_bgl,
            field_eval_pl,
            field_pack_bgl,
            field_pack_pipeline,
            field_eval_cache: Mutex::new(HashMap::new()),
            _dummy_vol_tex: dummy_vol_tex,
            dummy_vol_view,
            pool: Mutex::new(GpuPool {
                targets: None,
                mesh: None,
                volume: None,
                sim_bufs: DynamicSimBuffers::default(),
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                iosurface_lru_tick: 0,
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                iosurfaces: HashMap::new(),
            }),
            cache: Mutex::new(Vec::with_capacity(FRAME_CACHE_CAPACITY)),
        })
    }

    fn upload_dynamic_sim(&self, sim_bufs: &mut DynamicSimBuffers, sim: Option<&DynamicSim3D>) {
        let Some(sim) = sim.filter(|s| !s.is_empty()) else {
            sim_bufs.dyn_index_count = 0;
            sim_bufs.sphere_count = 0;
            sim_bufs.cyl_count = 0;
            sim_bufs.last_hash = 0;
            return;
        };
        if sim_bufs.last_hash == sim.hash && sim.hash != 0 {
            return;
        }
        sim_bufs.last_hash = sim.hash;
        if !sim.mesh.is_empty() {
            let vbytes = bytemuck::cast_slice(&sim.mesh.vertices);
            let need_v = sim_bufs
                .dyn_vb
                .as_ref()
                .is_none_or(|(_, cap)| *cap < vbytes.len());
            if need_v {
                let cap = vbytes.len().next_power_of_two().max(4096);
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-dyn-vb"),
                    size: cap as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                sim_bufs.dyn_vb = Some((buf, cap));
            }
            if let Some((ref buf, _)) = sim_bufs.dyn_vb {
                self.queue.write_buffer(buf, 0, vbytes);
            }

            let ibytes = bytemuck::cast_slice(&sim.mesh.indices);
            let need_i = sim_bufs
                .dyn_ib
                .as_ref()
                .is_none_or(|(_, cap)| *cap < ibytes.len());
            if need_i {
                let cap = ibytes.len().next_power_of_two().max(4096);
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-dyn-ib"),
                    size: cap as u64,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                sim_bufs.dyn_ib = Some((buf, cap));
            }
            if let Some((ref buf, _)) = sim_bufs.dyn_ib {
                self.queue.write_buffer(buf, 0, ibytes);
            }
            sim_bufs.dyn_index_count = sim.mesh.indices.len() as u32;
        } else {
            sim_bufs.dyn_index_count = 0;
        }

        if !sim.spheres.is_empty() {
            let bytes = bytemuck::cast_slice(&sim.spheres);
            let need = sim_bufs
                .sphere_vb
                .as_ref()
                .is_none_or(|(_, cap)| *cap < bytes.len());
            if need {
                let cap = bytes.len().next_power_of_two().max(2048);
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-sim-spheres"),
                    size: cap as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                sim_bufs.sphere_vb = Some((buf, cap));
            }
            if let Some((ref buf, _)) = sim_bufs.sphere_vb {
                self.queue.write_buffer(buf, 0, bytes);
            }
            sim_bufs.sphere_count = sim.spheres.len() as u32;
        } else {
            sim_bufs.sphere_count = 0;
        }

        if !sim.cylinders.is_empty() {
            let bytes = bytemuck::cast_slice(&sim.cylinders);
            let need = sim_bufs
                .cyl_vb
                .as_ref()
                .is_none_or(|(_, cap)| *cap < bytes.len());
            if need {
                let cap = bytes.len().next_power_of_two().max(2048);
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-sim-cyls"),
                    size: cap as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                sim_bufs.cyl_vb = Some((buf, cap));
            }
            if let Some((ref buf, _)) = sim_bufs.cyl_vb {
                self.queue.write_buffer(buf, 0, bytes);
            }
            sim_bufs.cyl_count = sim.cylinders.len() as u32;
        } else {
            sim_bufs.cyl_count = 0;
        }
    }

    fn draw_peel_geometry<'a>(
        &'a self,
        rp: &mut wgpu::RenderPass<'a>,
        bg: &'a wgpu::BindGroup,
        gpu_mesh: &'a PersistentMesh,
        sim_bufs: &'a DynamicSimBuffers,
    ) {
        rp.set_pipeline(&self.peel_pipeline);
        rp.set_bind_group(0, bg, &[]);
        if gpu_mesh.index_count > 0 {
            rp.set_vertex_buffer(0, gpu_mesh.vb.slice(..));
            rp.set_index_buffer(gpu_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
        }
        if sim_bufs.dyn_index_count > 0
            && let (Some((vb, _)), Some((ib, _))) = (&sim_bufs.dyn_vb, &sim_bufs.dyn_ib)
        {
            rp.set_vertex_buffer(0, vb.slice(..));
            rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..sim_bufs.dyn_index_count, 0, 0..1);
        }
        if sim_bufs.sphere_count > 0
            && let Some((inst_vb, _)) = &sim_bufs.sphere_vb
        {
            rp.set_pipeline(&self.sphere_peel_pipeline);
            rp.set_bind_group(0, bg, &[]);
            rp.set_vertex_buffer(0, self.unit_sphere_vb.slice(..));
            rp.set_vertex_buffer(1, inst_vb.slice(..));
            rp.set_index_buffer(self.unit_sphere_ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.unit_sphere_indices, 0, 0..sim_bufs.sphere_count);
        }
        if sim_bufs.cyl_count > 0
            && let Some((inst_vb, _)) = &sim_bufs.cyl_vb
        {
            rp.set_pipeline(&self.cyl_peel_pipeline);
            rp.set_bind_group(0, bg, &[]);
            rp.set_vertex_buffer(0, self.unit_cyl_vb.slice(..));
            rp.set_vertex_buffer(1, inst_vb.slice(..));
            rp.set_index_buffer(self.unit_cyl_ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.unit_cyl_indices, 0, 0..sim_bufs.cyl_count);
        }
    }

    fn get_or_compile_field_eval_pipeline(
        &self,
        wgsl_hash: u64,
        wgsl_source: &str,
    ) -> Arc<wgpu::ComputePipeline> {
        if let Ok(cache) = self.field_eval_cache.lock()
            && let Some(cp) = cache.get(&wgsl_hash)
        {
            return Arc::clone(cp);
        }
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("math3d-field-eval-wgsl"),
                source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
            });
        let cp = Arc::new(
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("math3d-field-eval-cp"),
                    layout: Some(&self.field_eval_pl),
                    module: &module,
                    entry_point: Some("cs_eval"),
                    compilation_options: Default::default(),
                    cache: None,
                }),
        );
        if let Ok(mut cache) = self.field_eval_cache.lock() {
            if cache.len() >= 64 {
                cache.clear();
            }
            cache.insert(wgsl_hash, Arc::clone(&cp));
        }
        cp
    }

    fn ensure_volume_uploaded(
        &self,
        slot: &mut Option<PersistentVolume>,
        vol: Option<&VolumeRenderInput<'_>>,
    ) -> u64 {
        let Some(vi) = vol else {
            return 0;
        };
        let Some(v) = vi.source.as_cpu() else {
            // GPU 零拷贝路径：直接以 TextureView 指针作为 BindGroup 稳定键，旋转/步进每帧 0 拷贝、0 BindGroup 重建
            return match &vi.source {
                VolumeSource::Gpu { view, .. } => (Arc::as_ptr(view) as u64) | 1,
                VolumeSource::Cpu(_) | VolumeSource::CpuOwned(_) => 0,
            };
        };
        if v.nx == 0 || v.ny == 0 || v.nz == 0 {
            return 0;
        }
        if let Some(p) = slot.as_ref()
            && p.hash == v.content_hash
        {
            return p.view_id;
        }

        // 全 GPU 符号追踪计算路径：零 CPU 体素求值、零 3D 纹理上传，支持滑块实时形变 60–120 FPS 原地刷新
        if let Some(prog) = &v.gpu_program {
            let need_realloc = slot.as_ref().is_none_or(|p| {
                p.gpu_scratch.as_ref().is_none_or(|s| {
                    s.nx != v.nx || s.ny != v.ny || s.nz != v.nz || s.consts_cap < prog.consts.len()
                })
            });
            if need_realloc {
                let extent = wgpu::Extent3d {
                    width: v.nx,
                    height: v.ny,
                    depth_or_array_layers: v.nz,
                };
                let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("math3d-vol3d-gpu-field"),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let view = tex.create_view(&Default::default());
                let storage_view = tex.create_view(&Default::default());
                let eval_uni_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-field-eval-uni"),
                    size: std::mem::size_of::<FieldEvalUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let pack_uni_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-field-pack-uni"),
                    size: std::mem::size_of::<FieldPackUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let consts_cap = prog.consts.len().next_power_of_two().max(64);
                let consts_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-field-consts"),
                    size: (consts_cap * std::mem::size_of::<f32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let cells = (v.nx as u64) * (v.ny as u64) * (v.nz as u64);
                let raw_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-field-raw"),
                    size: (cells * 8).max(16),
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let stats_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("math3d-field-stats"),
                    size: 16,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let eval_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("math3d-field-eval-bg"),
                    layout: &self.field_eval_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: eval_uni_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: consts_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: raw_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: stats_buf.as_entire_binding(),
                        },
                    ],
                });
                let pack_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("math3d-field-pack-bg"),
                    layout: &self.field_pack_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: pack_uni_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: raw_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: stats_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&storage_view),
                        },
                    ],
                });
                let view_id =
                    NEXT_VOL_VIEW_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) << 1;
                *slot = Some(PersistentVolume {
                    hash: 0,
                    view_id,
                    _tex: tex,
                    view,
                    gpu_scratch: Some(GpuFieldScratch {
                        nx: v.nx,
                        ny: v.ny,
                        nz: v.nz,
                        eval_uni_buf,
                        pack_uni_buf,
                        consts_buf,
                        consts_cap,
                        _raw_buf: raw_buf,
                        stats_buf,
                        _storage_view: storage_view,
                        eval_bg,
                        pack_bg,
                    }),
                });
            }

            let eval_cp =
                self.get_or_compile_field_eval_pipeline(prog.wgsl_hash, &prog.wgsl_source);
            if let Some(p) = slot.as_mut()
                && let Some(sc) = p.gpu_scratch.as_ref()
            {
                let eu = FieldEvalUniforms {
                    dims: [v.nx, v.ny, v.nz, 0],
                    bmin: [
                        prog.bounds[0] as f32,
                        prog.bounds[2] as f32,
                        prog.bounds[4] as f32,
                        0.0,
                    ],
                    bmax: [
                        prog.bounds[1] as f32,
                        prog.bounds[3] as f32,
                        prog.bounds[5] as f32,
                        0.0,
                    ],
                };
                let mut flags = 0u32;
                if v.diverging {
                    flags |= 1u32;
                }
                if v.dual_channel {
                    flags |= 2u32;
                }
                let exp_rng = if let Some([ra, rb]) = prog.explicit_range {
                    flags |= 4u32;
                    [ra as f32, rb as f32, 0.0, 0.0]
                } else {
                    [0.0; 4]
                };
                let pu = FieldPackUniforms {
                    dims_flags: [v.nx, v.ny, v.nz, flags],
                    explicit_rng: exp_rng,
                };
                let stats_init: [u32; 4] = [
                    f32_to_ord_u32(1e30),
                    f32_to_ord_u32(-1e30),
                    f32_to_ord_u32(0.0),
                    f32_to_ord_u32(0.0),
                ];
                self.queue
                    .write_buffer(&sc.eval_uni_buf, 0, bytemuck::bytes_of(&eu));
                self.queue
                    .write_buffer(&sc.pack_uni_buf, 0, bytemuck::bytes_of(&pu));
                self.queue
                    .write_buffer(&sc.consts_buf, 0, bytemuck::cast_slice(&prog.consts));
                self.queue
                    .write_buffer(&sc.stats_buf, 0, bytemuck::cast_slice(&stats_init));

                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("math3d-field-compute-enc"),
                    });
                let gx = v.nx.div_ceil(4);
                let gy = v.ny.div_ceil(4);
                let gz = v.nz.div_ceil(4);
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("math3d-field-eval-pass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&eval_cp);
                    cp.set_bind_group(0, &sc.eval_bg, &[]);
                    cp.dispatch_workgroups(gx, gy, gz);
                }
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("math3d-field-pack-pass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.field_pack_pipeline);
                    cp.set_bind_group(0, &sc.pack_bg, &[]);
                    cp.dispatch_workgroups(gx, gy, gz);
                }
                self.queue.submit(Some(enc.finish()));
                p.hash = v.content_hash;
                return p.view_id;
            }
        }

        // CPU 回退路径（显式 ndarray / 动态不可追踪函数）
        if v.voxels.len() < (v.nx * v.ny * v.nz * 4) as usize {
            return 0;
        }
        let extent = wgpu::Extent3d {
            width: v.nx,
            height: v.ny,
            depth_or_array_layers: v.nz,
        };
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("math3d-vol3d"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &v.voxels[..(v.nx * v.ny * v.nz * 4) as usize],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(v.nx * 4),
                rows_per_image: Some(v.ny),
            },
            extent,
        );
        let view = tex.create_view(&Default::default());
        let view_id = NEXT_VOL_VIEW_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) << 1;
        *slot = Some(PersistentVolume {
            hash: v.content_hash,
            view_id,
            _tex: tex,
            view,
            gpu_scratch: None,
        });
        view_id
    }

    fn ensure_hdr_targets(
        &self,
        targets: &mut PersistentTargets,
        vol_view: &wgpu::TextureView,
        vol_hash: u64,
        sprites: Option<&SpriteRenderInput>,
    ) {
        let extent = wgpu::Extent3d {
            width: targets.width,
            height: targets.height,
            depth_or_array_layers: 1,
        };
        if targets.hdr.is_none() {
            let accum_hdr_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("math3d-accum-hdr"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let accum_hdr_view = accum_hdr_tex.create_view(&Default::default());
            let depth_first_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("math3d-depth-first"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let depth_first_view = depth_first_tex.create_view(&Default::default());
            let vol_uniform_bufs: [wgpu::Buffer; DEPTH_PEEL_PASSES as usize] =
                std::array::from_fn(|_| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("math3d-vol-ub"),
                        size: std::mem::size_of::<VolumeUniforms>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                });
            let resolve_uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("math3d-resolve-ub"),
                size: std::mem::size_of::<VolumeUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let sprite_uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("math3d-sprite-ub"),
                size: std::mem::size_of::<SpriteUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let resolve_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("math3d-resolve-bg"),
                layout: &self.resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: resolve_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&accum_hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });
            targets.hdr = Some(HdrTargets {
                _accum_hdr_tex: accum_hdr_tex,
                accum_hdr_view,
                depth_first_tex,
                depth_first_view,
                vol_uniform_bufs,
                resolve_uniform_buf,
                sprite_uniform_buf,
                resolve_bg,
                under_vol_bgs: None,
                sprite_bg: None,
            });
        }
        let Some(hdr) = targets.hdr.as_mut() else {
            return;
        };
        let need_bgs = hdr
            .under_vol_bgs
            .as_ref()
            .is_none_or(|(h, _)| *h != vol_hash);
        if need_bgs {
            let bgs: [wgpu::BindGroup; DEPTH_PEEL_PASSES as usize] = std::array::from_fn(|pass| {
                let prev_depth_idx = 1 - (pass % 2);
                let curr_depth_idx = pass % 2;
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("math3d-under-vol-bg"),
                    layout: &self.under_vol_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: hdr.vol_uniform_bufs[pass].as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&targets.peel_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                &targets.depth_views[prev_depth_idx],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &targets.depth_views[curr_depth_idx],
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(vol_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                    ],
                })
            });
            hdr.under_vol_bgs = Some((vol_hash, bgs));
        }
        if let Some(sp) = sprites {
            let sp_key = sp.world_id;
            if hdr.sprite_bg.as_ref().is_none_or(|(k, _)| *k != sp_key) {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("math3d-sprite-bg"),
                    layout: &self.sprite_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: hdr.sprite_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: sp.buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&hdr.depth_first_view),
                        },
                    ],
                });
                hdr.sprite_bg = Some((sp_key, bg));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_3d_passes(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &PersistentTargets,
        gpu_mesh: &PersistentMesh,
        sim_bufs: &DynamicSimBuffers,
        final_target_view: &wgpu::TextureView,
        is_bgra: bool,
        out_w: u32,
        volume: Option<&VolumeRenderInput<'_>>,
        sprites: Option<&SpriteRenderInput>,
        bg: Option<tutorlang::SceneColor>,
        camera: SpatialProjection,
        logical_w: f32,
        logical_h: f32,
    ) {
        let ssaa_k = targets.width as f32 / out_w.max(1) as f32;
        let has_hidden = gpu_mesh.hidden_index_count > 0
            && gpu_mesh.hidden_vb.is_some()
            && gpu_mesh.hidden_ib.is_some();
        let use_hdr = volume.is_some() || sprites.is_some() || bg.is_some();
        if use_hdr && let Some(hdr) = targets.hdr.as_ref() {
            let (cam_origin, cam_right, cam_up, cam_fwd) =
                camera.ortho_ray_basis(logical_w, logical_h);
            let is_darkfield = bg.is_some_and(|c| !crate::color::scene_color_is_light(c));
            if let Some(sp) = sprites {
                let r_len = (cam_right[0] * cam_right[0]
                    + cam_right[1] * cam_right[1]
                    + cam_right[2] * cam_right[2])
                    .sqrt()
                    .max(1e-5);
                let u_len = (cam_up[0] * cam_up[0] + cam_up[1] * cam_up[1] + cam_up[2] * cam_up[2])
                    .sqrt()
                    .max(1e-5);
                let su = SpriteUniforms {
                    view_proj: camera.view_proj_col_major(logical_w, logical_h),
                    cam_right_scale: [
                        cam_right[0] / r_len,
                        cam_right[1] / r_len,
                        cam_right[2] / r_len,
                        0.92,
                    ],
                    cam_up_opacity: [
                        cam_up[0] / u_len,
                        cam_up[1] / u_len,
                        cam_up[2] / u_len,
                        sp.opacity.clamp(0.05, 1.0) as f32,
                    ],
                    world_center_dark: [
                        camera.world_center()[0] as f32,
                        camera.world_center()[1] as f32,
                        camera.world_center()[2] as f32,
                        if is_darkfield { 1.0 } else { 0.0 },
                    ],
                    axis_scale_pad: [
                        camera.axis_scale[0] as f32,
                        camera.axis_scale[1] as f32,
                        camera.axis_scale[2] as f32,
                        0.0,
                    ],
                };
                self.queue
                    .write_buffer(&hdr.sprite_uniform_buf, 0, bytemuck::bytes_of(&su));
            }
            let (vol_min, vol_max, opacity, cmap_id, mut flags_bits, light_xyz) =
                if let Some(vi) = volume {
                    let mut bits = 4u32; // bit2 = has_vol
                    if vi.diverging() {
                        bits |= 1u32;
                    }
                    if vi.dual_channel() {
                        bits |= 2u32;
                    }
                    (
                        [
                            vi.display_min[0],
                            vi.display_min[1],
                            vi.display_min[2],
                            vi.emission_scale() as f32,
                        ],
                        [vi.display_max[0], vi.display_max[1], vi.display_max[2], 0.0],
                        vi.opacity() as f32,
                        cmap_name_to_id(vi.cmap()),
                        bits,
                        vi.light_dir,
                    )
                } else {
                    (
                        [0.0, 0.0, 0.0, 1.0],
                        [0.0; 4],
                        0.0,
                        3.0,
                        0u32,
                        [0.55, 0.35, 0.76],
                    )
                };
            if is_darkfield {
                flags_bits |= 8u32;
            }
            let bloom_strength = if is_darkfield {
                0.72_f32
            } else if volume.is_some() || sprites.is_some() {
                0.15_f32
            } else {
                0.0_f32
            };
            let bg_lin = if let Some(c) = bg {
                [
                    (c.r as f32).max(0.0).powf(2.2),
                    (c.g as f32).max(0.0).powf(2.2),
                    (c.b as f32).max(0.0).powf(2.2),
                    1.0_f32,
                ]
            } else {
                [0.0; 4]
            };
            for pass in 0..DEPTH_PEEL_PASSES {
                let vu = VolumeUniforms {
                    cam_origin,
                    cam_right,
                    cam_up,
                    cam_fwd,
                    vol_min,
                    vol_max,
                    opt: [opacity, cmap_id, flags_bits as f32, pass as f32],
                    light_dir: [light_xyz[0], light_xyz[1], light_xyz[2], bloom_strength],
                    bg_lin,
                };
                self.queue.write_buffer(
                    &hdr.vol_uniform_bufs[pass as usize],
                    0,
                    bytemuck::bytes_of(&vu),
                );
                if pass == 0 {
                    let mut vu_resolve = vu;
                    vu_resolve.opt[0] = ssaa_k;
                    self.queue.write_buffer(
                        &hdr.resolve_uniform_buf,
                        0,
                        bytemuck::bytes_of(&vu_resolve),
                    );
                }
            }

            let Some((_, under_vol_bgs)) = hdr.under_vol_bgs.as_ref() else {
                return;
            };
            for pass in 0..DEPTH_PEEL_PASSES {
                let curr_depth_idx = (pass % 2) as usize;
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("math3d-peel-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &targets.peel_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &targets.depth_views[curr_depth_idx],
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    self.draw_peel_geometry(
                        &mut rp,
                        &targets.peel_bgs[pass as usize],
                        gpu_mesh,
                        sim_bufs,
                    );
                }
                if pass == 0 && sprites.is_some() {
                    // 捕获首层最近不透明表面深度（如中央黑洞球体），用于 3D 精灵精确前后遮挡
                    encoder.copy_texture_to_texture(
                        targets.depth_a.as_image_copy(),
                        hdr.depth_first_tex.as_image_copy(),
                        wgpu::Extent3d {
                            width: targets.width,
                            height: targets.height,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                if pass == 0 && has_hidden {
                    encoder.copy_texture_to_texture(
                        targets.depth_a.as_image_copy(),
                        targets.depth_front.as_image_copy(),
                        wgpu::Extent3d {
                            width: targets.width,
                            height: targets.height,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                {
                    let load_op = if pass == 0 {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    } else {
                        wgpu::LoadOp::Load
                    };
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("math3d-under-vol-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &hdr.accum_hdr_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_op,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    rp.set_pipeline(&self.under_vol_pipeline);
                    rp.set_bind_group(0, &under_vol_bgs[pass as usize], &[]);
                    rp.draw(0..3, 0..1);
                }
            }

            // 立体几何自动被遮挡虚线（HDR 路径）
            if has_hidden
                && let (Some(hvb), Some(hib)) =
                    (gpu_mesh.hidden_vb.as_ref(), gpu_mesh.hidden_ib.as_ref())
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("math3d-hidden-edge-hdr-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr.accum_hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth_front_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                rp.set_pipeline(&self.hidden_edge_hdr_pipeline);
                rp.set_bind_group(0, &targets.hidden_bg, &[]);
                rp.set_vertex_buffer(0, hvb.slice(..));
                rp.set_index_buffer(hib.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..gpu_mesh.hidden_index_count, 0, 0..1);
            }

            // Phase 3：零拷贝 3D 软光斑粒子直接叠加进线性 HDR 帧缓冲（支持 8192 星辰发光 + Bloom）
            if let (Some(sp), Some((_, sp_bg))) = (sprites, hdr.sprite_bg.as_ref())
                && sp.count > 0
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("math3d-sprite-3d-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &hdr.accum_hdr_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                rp.set_pipeline(&self.sprite_pipeline);
                rp.set_bind_group(0, sp_bg, &[]);
                rp.draw(0..6, 0..sp.count);
            }

            // 最终 HDR Resolve：合成背板 + 柔和 Bloom + ACES 色调映射 -> 目标 sRGB 表面
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("math3d-resolve-hdr-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: final_target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            let pipe = if is_bgra {
                &self.resolve_bgra_pipeline
            } else {
                &self.resolve_pipeline
            };
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            let pipe = {
                let _ = is_bgra;
                &self.resolve_pipeline
            };
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, &hdr.resolve_bg, &[]);
            rp.draw(0..3, 0..1);
            return;
        }

        // 标准白底路径：全部在 2× 内部超采样分辨率完成 Depth Peeling + 被遮挡虚线，再经 4-tap RGSS Resolve 输出
        for pass in 0..DEPTH_PEEL_PASSES {
            let curr_depth_idx = (pass % 2) as usize;
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("math3d-peel-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.peel_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth_views[curr_depth_idx],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                self.draw_peel_geometry(
                    &mut rp,
                    &targets.peel_bgs[pass as usize],
                    gpu_mesh,
                    sim_bufs,
                );
            }
            if pass == 0 && has_hidden {
                encoder.copy_texture_to_texture(
                    targets.depth_a.as_image_copy(),
                    targets.depth_front.as_image_copy(),
                    wgpu::Extent3d {
                        width: targets.width,
                        height: targets.height,
                        depth_or_array_layers: 1,
                    },
                );
            }
            {
                let load_op = if pass == 0 {
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                } else {
                    wgpu::LoadOp::Load
                };
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("math3d-under-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.ssaa_accum_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                rp.set_pipeline(&self.under_pipeline);
                rp.set_bind_group(0, &targets.under_bg, &[]);
                rp.draw(0..3, 0..1);
            }
        }

        // 立体几何教材级自动被遮挡虚线（在 2× SSAA 超采样画布上叠加，旋转视角实时随遮挡边界切换虚实）
        if has_hidden
            && let (Some(hvb), Some(hib)) =
                (gpu_mesh.hidden_vb.as_ref(), gpu_mesh.hidden_ib.as_ref())
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("math3d-hidden-edge-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.ssaa_accum_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_front_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_pipeline(&self.hidden_edge_pipeline);
            rp.set_bind_group(0, &targets.hidden_bg, &[]);
            rp.set_vertex_buffer(0, hvb.slice(..));
            rp.set_index_buffer(hib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..gpu_mesh.hidden_index_count, 0, 0..1);
        }

        // 2× RGSS 旋转网格亚像素滤波 Resolve -> 输出表面（消除 1px 曲线/球体/坐标轴阶梯锯齿）
        {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            let resolve_pipe = if is_bgra {
                &self.ssaa_resolve_bgra_pipeline
            } else {
                &self.ssaa_resolve_pipeline
            };
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            let resolve_pipe = {
                let _ = is_bgra;
                &self.ssaa_resolve_pipeline
            };
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("math3d-ssaa-resolve-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: final_target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            rp.set_pipeline(resolve_pipe);
            rp.set_bind_group(0, &targets.ssaa_resolve_bg, &[]);
            rp.draw(0..3, 0..1);
        }
    }

    fn ensure_targets(
        &self,
        pool: &mut GpuPool,
        render_w: u32,
        render_h: u32,
        out_w: u32,
        out_h: u32,
        need_readback: bool,
    ) {
        let render_extent = wgpu::Extent3d {
            width: render_w,
            height: render_h,
            depth_or_array_layers: 1,
        };
        let need_rebuild = pool
            .targets
            .as_ref()
            .is_none_or(|t| t.width != render_w || t.height != render_h);
        if need_rebuild {
            let make_color = |label, usage| {
                self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: render_extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage,
                    view_formats: &[],
                })
            };
            let make_depth = |label, usage| {
                self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: render_extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage,
                    view_formats: &[],
                })
            };
            let peel_tex = make_color(
                "peel-color",
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let ssaa_accum_tex = make_color(
                "ssaa-accum-color",
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let depth_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC;
            let depth_a = make_depth("depth-a", depth_usage);
            let depth_b = make_depth("depth-b", depth_usage);
            let depth_front = make_depth(
                "depth-front",
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
            );
            let peel_view = peel_tex.create_view(&Default::default());
            let ssaa_accum_view = ssaa_accum_tex.create_view(&Default::default());
            let depth_views = [
                depth_a.create_view(&Default::default()),
                depth_b.create_view(&Default::default()),
            ];
            let depth_front_view = depth_front.create_view(&Default::default());
            let uniform_bufs: [wgpu::Buffer; DEPTH_PEEL_PASSES as usize] =
                std::array::from_fn(|i| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(if i == 0 { "math3d-ub-0" } else { "math3d-ub-n" }),
                        size: std::mem::size_of::<Uniforms>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                });
            let peel_bgs: [wgpu::BindGroup; DEPTH_PEEL_PASSES as usize] =
                std::array::from_fn(|pass| {
                    let prev_depth_idx = 1 - (pass % 2);
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("math3d-peel-bg"),
                        layout: &self.peel_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uniform_bufs[pass].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    &depth_views[prev_depth_idx],
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                            },
                        ],
                    })
                });
            let under_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("math3d-under-bg"),
                layout: &self.under_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&peel_view),
                }],
            });
            let ssaa_resolve_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("math3d-ssaa-resolve-bg"),
                layout: &self.ssaa_resolve_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&ssaa_accum_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });
            let hidden_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("math3d-hidden-bg"),
                layout: &self.hidden_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_bufs[0].as_entire_binding(),
                }],
            });
            pool.targets = Some(PersistentTargets {
                width: render_w,
                height: render_h,
                _peel_tex: peel_tex,
                peel_view,
                depth_a,
                _depth_b: depth_b,
                depth_views,
                depth_front,
                depth_front_view,
                _ssaa_accum_tex: ssaa_accum_tex,
                ssaa_accum_view,
                ssaa_resolve_bg,
                uniform_bufs,
                peel_bgs,
                under_bg,
                hidden_bg,
                readback: None,
                hdr: None,
            });
        }
        if need_readback
            && let Some(t) = pool.targets.as_mut()
            && t.readback
                .as_ref()
                .is_none_or(|r| r.width != out_w || r.height != out_h)
        {
            let out_extent = wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            };
            let accum_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("accum-color"),
                size: out_extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let accum_view = accum_tex.create_view(&Default::default());
            let unpadded_bpr = out_w * 4;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr.div_ceil(align) * align;
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("math3d-readback"),
                size: u64::from(padded_bpr) * u64::from(out_h),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            t.readback = Some(ReadbackTargets {
                width: out_w,
                height: out_h,
                padded_bpr,
                accum_tex,
                accum_view,
                readback,
            });
        }
    }

    fn ensure_mesh_uploaded(&self, pool: &mut GpuPool, mesh: &GpuMesh) {
        if pool.mesh.as_ref().is_some_and(|m| m.hash == mesh.hash) {
            return;
        }
        let v_bytes: &[u8] = if mesh.vertices.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(&mesh.vertices)
        };
        let i_bytes: &[u8] = if mesh.indices.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(&mesh.indices)
        };
        let vb = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("math3d-vb"),
                contents: v_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            });
        let ib = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("math3d-ib"),
                contents: i_bytes,
                usage: wgpu::BufferUsages::INDEX,
            });
        let (hidden_vb, hidden_ib, hidden_index_count) = if !mesh.hidden_indices.is_empty() {
            let hvb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("math3d-hidden-vb"),
                    contents: bytemuck::cast_slice(&mesh.hidden_vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            let hib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("math3d-hidden-ib"),
                    contents: bytemuck::cast_slice(&mesh.hidden_indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
            (Some(hvb), Some(hib), mesh.hidden_indices.len() as u32)
        } else {
            (None, None, 0)
        };
        pool.mesh = Some(PersistentMesh {
            hash: mesh.hash,
            vb,
            ib,
            index_count: mesh.indices.len() as u32,
            hidden_vb,
            hidden_ib,
            hidden_index_count,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn render(
        &self,
        mesh: &GpuMesh,
        sim: Option<&DynamicSim3D>,
        volume: Option<VolumeRenderInput<'_>>,
        sprites: Option<SpriteRenderInput>,
        bg: Option<tutorlang::SceneColor>,
        camera: SpatialProjection,
        logical_w: f32,
        logical_h: f32,
        width: u32,
        height: u32,
    ) -> Option<Arc<[u8]>> {
        let has_sim = sim.is_some_and(|s| !s.is_empty());
        if width == 0
            || height == 0
            || logical_w <= 0.0
            || logical_h <= 0.0
            || (mesh.is_empty()
                && !has_sim
                && volume.is_none()
                && sprites.is_none()
                && bg.is_none())
        {
            return None;
        }
        // 使用逻辑尺寸构造投影矩阵，确保 HiDPI（dpr=2）下与 2D 叠加层像素级精确对齐
        let view_proj = camera.view_proj_col_major(logical_w, logical_h);
        let combined_hash =
            combine_render_hash(mesh.hash, sim, volume.as_ref(), sprites.as_ref(), bg);
        let db = camera.display_bounds();
        let key = frame_cache_key(combined_hash, &view_proj, &db, width, height);
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(pos) = guard
                .iter()
                .position(|e| e.key == key && e.width == width && e.height == height)
            {
                let hit = guard.remove(pos);
                let pixels = Arc::clone(&hit.pixels);
                guard.push(hit);
                return Some(pixels);
            }
        }

        let mut pool = self.pool.lock().ok()?;
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let (rw, rh) = compute_ssaa_dims(width, height, volume.is_none());

        // 1. 按内部超采样尺寸常驻复用全部离屏纹理、Uniform Buffer、BindGroup 与 Readback Buffer
        self.ensure_targets(&mut pool, rw, rh, width, height, true);

        // 2. 按 mesh.hash 常驻 GPU 顶点/索引缓冲（含被遮挡虚线缓冲；旋转视角零上传）
        self.ensure_mesh_uploaded(&mut pool, mesh);

        self.upload_dynamic_sim(&mut pool.sim_bufs, sim);
        let use_hdr = volume.is_some() || sprites.is_some() || bg.is_some();
        let vol_hash = self.ensure_volume_uploaded(&mut pool.volume, volume.as_ref());
        if use_hdr {
            let GpuPool {
                targets,
                volume: pool_vol,
                ..
            } = &mut *pool;
            let vol_view: &wgpu::TextureView = match volume.as_ref().map(|vi| &vi.source) {
                Some(VolumeSource::Gpu { view, .. }) => view.as_ref(),
                _ => pool_vol
                    .as_ref()
                    .filter(|v| vol_hash != 0 && v.view_id == vol_hash)
                    .map(|v| &v.view)
                    .unwrap_or(&self.dummy_vol_view),
            };
            if let Some(t) = targets.as_mut() {
                self.ensure_hdr_targets(t, vol_view, vol_hash, sprites.as_ref());
            }
        }
        let targets = pool.targets.as_ref()?;
        let gpu_mesh = pool.mesh.as_ref()?;
        let sim_bufs = &pool.sim_bufs;

        let depth_dir = camera.depth_direction();
        let cam_xyz = [
            -depth_dir[0] as f32,
            -depth_dir[1] as f32,
            -depth_dir[2] as f32,
        ];
        let db = camera.display_bounds();
        let box_min = [db[0][0] as f32, db[1][0] as f32, db[2][0] as f32, 0.0];
        let box_max = [db[0][1] as f32, db[1][1] as f32, db[2][1] as f32, 0.0];

        for pass in 0..DEPTH_PEEL_PASSES {
            let u = Uniforms {
                view_proj,
                box_min,
                box_max,
                camera_and_pass: [cam_xyz[0], cam_xyz[1], cam_xyz[2], pass as f32],
            };
            self.queue.write_buffer(
                &targets.uniform_bufs[pass as usize],
                0,
                bytemuck::bytes_of(&u),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("math3d-encoder"),
            });

        // 显式清空 depth_b 为 0.0，确保 pass == 0 采样 prev_depth 时不读取未初始化纹理
        {
            let _clear_prev = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("math3d-init-prev-depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_views[1],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }

        let rb = targets.readback.as_ref()?;
        self.encode_3d_passes(
            &mut encoder,
            targets,
            gpu_mesh,
            sim_bufs,
            &rb.accum_view,
            false,
            width,
            volume.as_ref(),
            sprites.as_ref(),
            bg,
            camera,
            logical_w,
            logical_h,
        );

        let padded_bpr = rb.padded_bpr;
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &rb.accum_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &rb.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            extent,
        );
        self.queue.submit(Some(encoder.finish()));

        let pixels = crate::gpu_surface::map_readback_rgba(
            &self.device,
            &rb.readback,
            width,
            height,
            padded_bpr,
        )?;
        drop(pool);

        if let Ok(mut guard) = self.cache.lock() {
            if guard.len() >= FRAME_CACHE_CAPACITY {
                guard.remove(0);
            }
            guard.push(CachedFrame {
                key,
                width,
                height,
                pixels: Arc::clone(&pixels),
            });
        }
        Some(pixels)
    }
}

/// 为非体渲染 3D 场景计算 2× 内部超采样尺寸（等比封顶 3200px，兼顾矢量级边缘抗锯齿与 60fps 显存预算）。
fn compute_ssaa_dims(width: u32, height: u32, enable_ssaa: bool) -> (u32, u32) {
    if !enable_ssaa {
        return (width, height);
    }
    let max_dim = width.max(height) as f64;
    let scale = if max_dim * 2.0 <= 3200.0 {
        2.0
    } else {
        (3200.0 / max_dim).clamp(1.0, 2.0)
    };
    let rw = ((width as f64 * scale).round() as u32).max(width);
    let rh = ((height as f64 * scale).round() as u32).max(height);
    (rw, rh)
}

fn combine_render_hash(
    mesh_hash: u64,
    sim: Option<&DynamicSim3D>,
    volume: Option<&VolumeRenderInput<'_>>,
    sprites: Option<&SpriteRenderInput>,
    bg: Option<tutorlang::SceneColor>,
) -> u64 {
    let mut h = DefaultHasher::new();
    mesh_hash.hash(&mut h);
    if let Some(s) = sim {
        s.hash.hash(&mut h);
    }
    if let Some(vi) = volume {
        1u8.hash(&mut h);
        vi.content_hash().hash(&mut h);
        vi.opacity().to_bits().hash(&mut h);
        vi.emission_scale().to_bits().hash(&mut h);
        vi.cmap().hash(&mut h);
        vi.diverging().hash(&mut h);
        vi.dual_channel().hash(&mut h);
        for v in vi
            .display_min
            .iter()
            .chain(vi.display_max.iter())
            .chain(vi.light_dir.iter())
        {
            v.to_bits().hash(&mut h);
        }
    }
    if let Some(sp) = sprites {
        3u8.hash(&mut h);
        sp.world_id.hash(&mut h);
        sp.frame_hash.hash(&mut h);
        sp.count.hash(&mut h);
        sp.opacity.to_bits().hash(&mut h);
    }
    if let Some(c) = bg {
        2u8.hash(&mut h);
        c.r.to_bits().hash(&mut h);
        c.g.to_bits().hash(&mut h);
        c.b.to_bits().hash(&mut h);
        c.a.to_bits().hash(&mut h);
    }
    h.finish()
}

fn frame_cache_key(
    mesh_hash: u64,
    view_proj: &[[f32; 4]; 4],
    bounds: &[[f64; 2]; 3],
    width: u32,
    height: u32,
) -> u64 {
    let mut h = DefaultHasher::new();
    mesh_hash.hash(&mut h);
    width.hash(&mut h);
    height.hash(&mut h);
    for col in view_proj {
        for f in col {
            f.to_bits().hash(&mut h);
        }
    }
    for range in bounds {
        for v in range {
            v.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

/// 离屏渲染 3D 网格（4-Pass Depth Peeling），返回预乘 sRGB RGBA8 像素缓冲。
/// `logical_w`/`logical_h` 为画布逻辑尺寸（用于对齐 2D 叠加层投影），`width`/`height` 为物理像素尺寸。
#[allow(dead_code)]
pub fn render_math3d_offscreen(
    mesh: &GpuMesh,
    camera: SpatialProjection,
    logical_w: f32,
    logical_h: f32,
    width: u32,
    height: u32,
) -> Option<Arc<[u8]>> {
    gpu()?.render(
        mesh, None, None, None, None, camera, logical_w, logical_h, width, height,
    )
}

/// 离屏渲染 3D 静态网格 + 动态仿真几何 + 可选 3D 体积场、零拷贝 3D 精灵与暗场 HDR 背板。
#[allow(clippy::too_many_arguments)]
pub fn render_math3d_offscreen_with_sim(
    mesh: &GpuMesh,
    sim: Option<&DynamicSim3D>,
    volume: Option<VolumeRenderInput<'_>>,
    sprites: Option<SpriteRenderInput>,
    bg: Option<tutorlang::SceneColor>,
    camera: SpatialProjection,
    logical_w: f32,
    logical_h: f32,
    width: u32,
    height: u32,
) -> Option<Arc<[u8]>> {
    gpu()?.render(
        mesh, sim, volume, sprites, bg, camera, logical_w, logical_h, width, height,
    )
}

/// macOS 零拷贝 3D 渲染：将 6-Pass Depth Peeling 直接输出到 Metal `IOSurface` 3-Slot 环，
/// 返回 `IOSurfaceID` 供 Core Animation `CALayer.contents` 在 GPU 上直显（0 CPU 像素回读、0 主线程阻塞）。
/// 切课或重设文档时释放常驻 3D IOSurface 环，防止跨课累积显存占用。
pub fn clear_math3d_iosurfaces() {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if let Some(Some(g)) = GPU_INSTANCE.get()
        && let Ok(mut pool) = g.pool.lock()
    {
        pool.iosurfaces.clear();
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[allow(dead_code)]
pub fn render_math3d_iosurface(
    mesh: &GpuMesh,
    camera: SpatialProjection,
    logical_w: f32,
    logical_h: f32,
    width: u32,
    height: u32,
) -> Option<u32> {
    gpu()?.render_iosurface(
        "__default__",
        mesh,
        None,
        None,
        None,
        None,
        camera,
        logical_w,
        logical_h,
        width,
        height,
    )
}

/// macOS 零拷贝 3D 渲染（按 `view_id` 独立 IOSurface 环 + 动态 3D 仿真几何 + 3D 体积场/零拷贝 3D 精灵与暗场 HDR 背板）。
#[cfg(any(target_os = "macos", target_os = "ios"))]
#[allow(clippy::too_many_arguments)]
pub fn render_math3d_iosurface_with_sim(
    view_id: &str,
    mesh: &GpuMesh,
    sim: Option<&DynamicSim3D>,
    volume: Option<VolumeRenderInput<'_>>,
    sprites: Option<SpriteRenderInput>,
    bg: Option<tutorlang::SceneColor>,
    camera: SpatialProjection,
    logical_w: f32,
    logical_h: f32,
    width: u32,
    height: u32,
) -> Option<u32> {
    gpu()?.render_iosurface(
        view_id, mesh, sim, volume, sprites, bg, camera, logical_w, logical_h, width, height,
    )
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Math3DGpu {
    #[allow(clippy::too_many_arguments)]
    fn render_iosurface(
        &self,
        view_id: &str,
        mesh: &GpuMesh,
        sim: Option<&DynamicSim3D>,
        volume: Option<VolumeRenderInput<'_>>,
        sprites: Option<SpriteRenderInput>,
        bg: Option<tutorlang::SceneColor>,
        camera: SpatialProjection,
        logical_w: f32,
        logical_h: f32,
        width: u32,
        height: u32,
    ) -> Option<u32> {
        let has_sim = sim.is_some_and(|s| !s.is_empty());
        if width == 0
            || height == 0
            || logical_w <= 0.0
            || logical_h <= 0.0
            || (mesh.is_empty()
                && !has_sim
                && volume.is_none()
                && sprites.is_none()
                && bg.is_none())
        {
            return None;
        }
        let view_proj = camera.view_proj_col_major(logical_w, logical_h);
        let combined_hash =
            combine_render_hash(mesh.hash, sim, volume.as_ref(), sprites.as_ref(), bg);
        let db = camera.display_bounds();
        let key = frame_cache_key(combined_hash, &view_proj, &db, width, height);

        let mut pool = self.pool.lock().ok()?;

        // 若尺寸与帧指纹完全一致，直接复用该视口上一帧 IOSurfaceID（0 GPU 工作）
        pool.iosurface_lru_tick = pool.iosurface_lru_tick.wrapping_add(1);
        let cur_tick = pool.iosurface_lru_tick;
        if let Some((used_at, ring)) = pool.iosurfaces.get_mut(view_id)
            && ring.width == width
            && ring.height == height
            && ring.last_key == key
            && let Some(id) = ring.last_id
        {
            *used_at = cur_tick;
            return Some(id);
        }

        // 1. 复用常驻 2× SSAA Depth Peeling 中间纹理与 BindGroup
        let (rw, rh) = compute_ssaa_dims(width, height, volume.is_none());
        self.ensure_targets(&mut pool, rw, rh, width, height, false);

        // 2. 复用常驻 GPU VBO/IBO（含被遮挡虚线缓冲；纯动态仿真场景允许静态网格为空）
        self.ensure_mesh_uploaded(&mut pool, mesh);

        self.upload_dynamic_sim(&mut pool.sim_bufs, sim);
        let use_hdr = volume.is_some() || sprites.is_some() || bg.is_some();
        let vol_hash = self.ensure_volume_uploaded(&mut pool.volume, volume.as_ref());
        if use_hdr {
            let GpuPool {
                targets,
                volume: pool_vol,
                ..
            } = &mut *pool;
            let vol_view: &wgpu::TextureView = match volume.as_ref().map(|vi| &vi.source) {
                Some(VolumeSource::Gpu { view, .. }) => view.as_ref(),
                _ => pool_vol
                    .as_ref()
                    .filter(|v| vol_hash != 0 && v.view_id == vol_hash)
                    .map(|v| &v.view)
                    .unwrap_or(&self.dummy_vol_view),
            };
            if let Some(t) = targets.as_mut() {
                self.ensure_hdr_targets(t, vol_view, vol_hash, sprites.as_ref());
            }
        }

        // 3. 按 view_id 独立复用/分配 3-Slot IOSurface 环（仅按 LRU 淘汰最久未用单个环，不误伤同帧兄弟视口）
        let need_ring = pool
            .iosurfaces
            .get(view_id)
            .is_none_or(|(_, r)| r.width != width || r.height != height);
        if need_ring {
            const MAX_IOSURFACE_RINGS: usize = 8;
            if pool.iosurfaces.len() >= MAX_IOSURFACE_RINGS
                && !pool.iosurfaces.contains_key(view_id)
            {
                if let Some(oldest_k) = pool
                    .iosurfaces
                    .iter()
                    .min_by_key(|(_, (t, _))| *t)
                    .map(|(k, _)| k.clone())
                {
                    pool.iosurfaces.remove(&oldest_k);
                }
            }
            pool.iosurfaces.insert(
                view_id.to_owned(),
                (cur_tick, macos_iosurface::IosurfaceRing::new(width, height)),
            );
        }

        let GpuPool {
            targets: Some(targets),
            mesh: Some(gpu_mesh),
            sim_bufs,
            iosurfaces,
            ..
        } = &mut *pool
        else {
            return None;
        };
        let (used_at, ring) = iosurfaces.get_mut(view_id)?;
        *used_at = cur_tick;

        let slot_idx = ring.acquire(&self.device)?;
        let target_view = &ring.slots[slot_idx].view;
        let surface_id = ring.slots[slot_idx].id;

        let depth_dir = camera.depth_direction();
        let cam_xyz = [
            -depth_dir[0] as f32,
            -depth_dir[1] as f32,
            -depth_dir[2] as f32,
        ];
        let db = camera.display_bounds();
        let box_min = [db[0][0] as f32, db[1][0] as f32, db[2][0] as f32, 0.0];
        let box_max = [db[0][1] as f32, db[1][1] as f32, db[2][1] as f32, 0.0];

        for pass in 0..DEPTH_PEEL_PASSES {
            let u = Uniforms {
                view_proj,
                box_min,
                box_max,
                camera_and_pass: [cam_xyz[0], cam_xyz[1], cam_xyz[2], pass as f32],
            };
            self.queue.write_buffer(
                &targets.uniform_bufs[pass as usize],
                0,
                bytemuck::bytes_of(&u),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("math3d-iosurface-encoder"),
            });
        {
            let _clear_prev = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("math3d-init-prev-depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_views[1],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }

        self.encode_3d_passes(
            &mut encoder,
            targets,
            gpu_mesh,
            sim_bufs,
            target_view,
            true,
            width,
            volume.as_ref(),
            sprites.as_ref(),
            bg,
            camera,
            logical_w,
            logical_h,
        );

        // 零拷贝提交：不读回 CPU，不等待 GPU 完成；Metal 与 Core Animation 自动按 IOSurface 同步直显！
        self.queue.submit(Some(encoder.finish()));
        ring.last_key = key;
        ring.last_id = Some(surface_id);
        Some(surface_id)
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
use crate::gpu_surface::ring as macos_iosurface;
