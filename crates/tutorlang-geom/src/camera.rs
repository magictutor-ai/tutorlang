use crate::{CanvasRect, LOGICAL_BOARD_SIZE, SpatialViewOptions};

#[derive(Debug, Clone, Copy)]
pub struct SpatialProjection {
    screen_center: [f64; 2],
    world_center: [f64; 3],
    yaw: (f64, f64),
    pitch: (f64, f64),
    pub scale: f64,
    pub plate_extent: f64,
    pub bounds: [[f64; 2]; 3],
    /// 各轴到等距显示空间的缩放因子（真实空间恒为 `[1, 1, 1]`；3D 函数图模式仅缩放显示位置，保留真实世界刻度与球体正圆）。
    pub axis_scale: [f64; 3],
}

impl SpatialProjection {
    pub fn from_view(
        frame: CanvasRect,
        options: SpatialViewOptions,
        fallback_angles: [f64; 2],
    ) -> Self {
        use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};
        let [logical_width, logical_height] = LOGICAL_BOARD_SIZE;
        let width = frame.width.max(1.0);
        let height = frame.height.max(1.0);
        let unit = (width / logical_width).min(height / logical_height);
        let [yaw, pitch] = options.direction.map_or(fallback_angles, |[x, y, z]| {
            // 将方向向量转为反向观察法线，再用球面角建立旋转矩阵。
            let horizontal = x.hypot(y);
            let yaw = if horizontal == 0.0 {
                0.0
            } else {
                -(-y).atan2(-x) - FRAC_PI_2
            };
            [yaw, (-z).atan2(horizontal)]
        });
        let (world_center, scale) = match options.bounds {
            Some([x0, x1, y0, y1, z0, z1]) => {
                let scale = (width / (x1 - x0))
                    .min(width / (y1 - y0))
                    .min(height / (z1 - z0))
                    * FRAC_1_SQRT_2
                    * 0.94;
                ([(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5], scale)
            }
            None => ([0.0, 0.0, 1.5], 50.0 * unit),
        };
        let viewport_extents =
            [width, width, height].map(|length| length * FRAC_1_SQRT_2 * 0.5 / scale);
        Self {
            screen_center: [frame.x + frame.width * 0.5, frame.y + frame.height * 0.5],
            world_center,
            yaw: yaw.sin_cos(),
            pitch: pitch.sin_cos(),
            scale,
            plate_extent: viewport_extents[0],
            bounds: std::array::from_fn(|axis| {
                let center = world_center[axis];
                let delta = viewport_extents[axis];
                [center - delta, center + delta]
            }),
            axis_scale: [1.0, 1.0, 1.0],
        }
    }

    /// 将世界坐标点映射到等距显示空间（围绕 `world_center` 按 `axis_scale` 缩放）。
    #[inline]
    pub fn to_display(self, p: [f64; 3]) -> [f64; 3] {
        [
            self.world_center[0] + (p[0] - self.world_center[0]) * self.axis_scale[0],
            self.world_center[1] + (p[1] - self.world_center[1]) * self.axis_scale[1],
            self.world_center[2] + (p[2] - self.world_center[2]) * self.axis_scale[2],
        ]
    }

    /// 返回等距显示空间下的包围盒边界（用于 3D 立方体边框、XY 底板与片元盒裁剪）。
    #[inline]
    pub fn display_bounds(self) -> [[f64; 2]; 3] {
        let lo = self.to_display([self.bounds[0][0], self.bounds[1][0], self.bounds[2][0]]);
        let hi = self.to_display([self.bounds[0][1], self.bounds[1][1], self.bounds[2][1]]);
        [[lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]]]
    }

    /// 3D 纯函数图像（`z = f(x, y)`）自适应显示比例：仅调整骨架显示高度/宽深，保持真实坐标刻度与球体/管径正圆。
    pub fn with_graph_aspect(mut self, frame: CanvasRect) -> Self {
        use std::f64::consts::FRAC_1_SQRT_2;
        let sx = (self.bounds[0][1] - self.bounds[0][0]).abs().max(1e-6);
        let sy = (self.bounds[1][1] - self.bounds[1][0]).abs().max(1e-6);
        let sz = (self.bounds[2][1] - self.bounds[2][0]).abs().max(1e-6);
        let xy_ratio = (sx / sy).max(sy / sx);
        let (ax, ay) = if xy_ratio > 1.8 {
            let ref_xy = (sx * sy).sqrt();
            (ref_xy / sx, ref_xy / sy)
        } else {
            (1.0, 1.0)
        };
        let disp_xy = 0.5 * (sx * ax + sy * ay);
        let az = if sz < disp_xy * 0.52 || sz > disp_xy * 1.75 {
            (disp_xy * 0.68) / sz
        } else {
            1.0
        };
        self.axis_scale = [ax, ay, az];
        let dx = (sx * ax).max(1e-6);
        let dy = (sy * ay).max(1e-6);
        let dz = (sz * az).max(1e-6);
        let width = frame.width.max(1.0);
        let height = frame.height.max(1.0);
        self.scale = (width / dx).min(width / dy).min(height / dz) * FRAC_1_SQRT_2 * 0.94;
        self
    }

    /// 返回当前正交相机的 `[yaw, pitch]` 弧度角。
    pub fn base_angles(self) -> [f64; 2] {
        [
            self.yaw.0.atan2(self.yaw.1),
            self.pitch.0.atan2(self.pitch.1),
        ]
    }

    /// 应用统一交互相机的旋转角与缩放倍率（供全 3D 视图共享；容许外层 `0.25×..24×` 叠乘构图系数后无损透传）。
    pub fn with_angles_and_zoom(mut self, yaw: f64, pitch: f64, zoom: f64) -> Self {
        let z = zoom.clamp(0.20, 48.0);
        self.yaw = yaw.sin_cos();
        self.pitch = pitch.sin_cos();
        if (z - 1.0).abs() > 1e-4 {
            self.scale *= z;
        }
        self
    }

    /// 构造围绕主视口屏幕偏移 `(dx_px, dy_px)` 放大 `zoom` 倍的 3D 显微镜目镜相机（保持与主视图完全一致的观测方向与盒裁剪范围）。
    pub fn zoomed_loupe(mut self, dx_px: f64, dy_px: f64, zoom: f64, ep_size: f64) -> Self {
        let (sin_yaw, cos_yaw) = self.yaw;
        let (sin_pitch, cos_pitch) = self.pitch;
        let s = self.scale.max(1e-6);
        let du = dx_px / s;
        let dv = -dy_px / s;
        self.world_center[0] += du * cos_yaw + dv * sin_yaw * sin_pitch;
        self.world_center[1] += -du * sin_yaw + dv * cos_yaw * sin_pitch;
        self.world_center[2] += dv * cos_pitch;
        self.scale *= zoom.clamp(1.0, 20.0);
        self.screen_center = [ep_size * 0.5, ep_size * 0.5];
        self
    }

    pub fn project(self, position: [f64; 3]) -> (f32, f32, f64) {
        let disp = self.to_display(position);
        let [x, y, z] = std::array::from_fn(|axis| disp[axis] - self.world_center[axis]);
        let (sin_yaw, cos_yaw) = self.yaw;
        let (sin_pitch, cos_pitch) = self.pitch;
        let horizontal = x * cos_yaw - y * sin_yaw;
        let longitudinal = x * sin_yaw + y * cos_yaw;
        (
            (self.screen_center[0] + horizontal * self.scale) as f32,
            (self.screen_center[1] - (longitudinal * sin_pitch + z * cos_pitch) * self.scale)
                as f32,
            longitudinal * cos_pitch - z * sin_pitch,
        )
    }

    /// 返回三维投影的屏幕原点，供像素取整时换算相对坐标。
    pub fn screen_center(self) -> (f32, f32) {
        (self.screen_center[0] as f32, self.screen_center[1] as f32)
    }

    pub fn is_below_ground(self) -> bool {
        self.pitch.0 < 0.0
    }

    /// 单位深度方向，沿射线数值增大的方向远离观察者。
    pub fn depth_direction(self) -> [f64; 3] {
        let (sin_yaw, cos_yaw) = self.yaw;
        let (sin_pitch, cos_pitch) = self.pitch;
        [sin_yaw * cos_pitch, cos_yaw * cos_pitch, -sin_pitch]
    }

    pub fn plane_patch(self, points: [[f64; 3]; 3]) -> Option<[[f64; 3]; 4]> {
        // 平面补丁范围与用户 3D display_bounds 保持一致，避免超出视口边界 1.414 倍
        let db = self.display_bounds();
        let half_height = (db[2][1] - self.world_center[2]) * 0.94;
        crate::spatial::plane_corners(points, self.world_center, half_height)
    }

    /// 返回当前 3D 视口中心点（世界坐标）。
    pub fn world_center(self) -> [f64; 3] {
        self.world_center
    }

    /// 根据 `ViewBounds` 与场景 3D AABB 自动计算 3D 正交投影（未指定轴自动 fit + 15% 留白）。
    pub fn from_scene_bounds(
        frame: CanvasRect,
        x: Option<[f64; 2]>,
        y: Option<[f64; 2]>,
        z: Option<[f64; 2]>,
        scene_aabb: Option<([f64; 3], [f64; 3])>,
        angles: [f64; 2],
    ) -> Self {
        let fit_axis = |explicit: Option<[f64; 2]>, idx: usize| -> [f64; 2] {
            if let Some([a, b]) = explicit {
                let lo = a.min(b);
                let hi = a.max(b);
                return if (hi - lo).abs() < 1e-6 {
                    [lo - 1.0, hi + 1.0]
                } else {
                    [lo, hi]
                };
            }
            if let Some((mn, mx)) = scene_aabb {
                let span = (mx[idx] - mn[idx]).max(2.0);
                let pad = span * 0.15;
                [mn[idx] - pad, mx[idx] + pad]
            } else {
                [-5.0, 5.0]
            }
        };
        let bx = fit_axis(x, 0);
        let by = fit_axis(y, 1);
        let bz = fit_axis(z, 2);
        let mut proj = Self::from_view(
            frame,
            SpatialViewOptions {
                bounds: Some([bx[0], bx[1], by[0], by[1], bz[0], bz[1]]),
                ..SpatialViewOptions::default()
            },
            angles,
        );
        proj.bounds = [bx, by, bz];
        proj
    }

    /// 生成与 `project()` 完全一致的列主序 4x4 正交 View-Projection 矩阵（供 wgpu / WebGL 2 使用）。
    /// NDC 约定：`x, y ∈ [-1, 1]`（y 向上），`z ∈ [0, 1]`（0 为最近，1 为最远）。
    pub fn view_proj_col_major(self, viewport_w: f32, viewport_h: f32) -> [[f32; 4]; 4] {
        let (sin_yaw, cos_yaw) = self.yaw;
        let (sin_pitch, cos_pitch) = self.pitch;
        let sx = (2.0 * self.scale / f64::from(viewport_w.max(1.0))) as f32;
        let sy = (2.0 * self.scale / f64::from(viewport_h.max(1.0))) as f32;
        let db = self.display_bounds();
        let depth_span = (db[0][1] - db[0][0])
            .hypot(db[1][1] - db[1][0])
            .hypot(db[2][1] - db[2][0])
            .max(1.0);
        let sz = (0.5 / depth_span) as f32;
        let [cx, cy, cz] = self.world_center;

        let r00 = (cos_yaw as f32) * sx;
        let r01 = (-sin_yaw as f32) * sx;
        let r02 = 0.0_f32;
        let t0 = -(r00 * cx as f32 + r01 * cy as f32);

        let r10 = (sin_yaw * sin_pitch) as f32 * sy;
        let r11 = (cos_yaw * sin_pitch) as f32 * sy;
        let r12 = (cos_pitch as f32) * sy;
        let t1 = -(r10 * cx as f32 + r11 * cy as f32 + r12 * cz as f32);

        let r20 = (sin_yaw * cos_pitch) as f32 * sz;
        let r21 = (cos_yaw * cos_pitch) as f32 * sz;
        let r22 = (-sin_pitch as f32) * sz;
        let t2 = 0.5_f32 - (r20 * cx as f32 + r21 * cy as f32 + r22 * cz as f32);

        [
            [r00, r10, r20, 0.0],
            [r01, r11, r21, 0.0],
            [r02, r12, r22, 0.0],
            [t0, t1, t2, 1.0],
        ]
    }

    /// 返回与 `view_proj_col_major` 严格互逆的正交像素光线基 `(origin_z0, right_ndc, up_ndc, fwd_ndc_z)`：
    /// 满足 `p(ndc_x, ndc_y, z) = origin_z0 + right_ndc * ndc_x + up_ndc * ndc_y + fwd_ndc_z * z`。
    pub fn ortho_ray_basis(
        self,
        viewport_w: f32,
        viewport_h: f32,
    ) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
        let (sin_yaw, cos_yaw) = self.yaw;
        let (sin_pitch, cos_pitch) = self.pitch;
        let inv_sx = (f64::from(viewport_w.max(1.0)) / (2.0 * self.scale.max(1e-6))) as f32;
        let inv_sy = (f64::from(viewport_h.max(1.0)) / (2.0 * self.scale.max(1e-6))) as f32;
        let db = self.display_bounds();
        let depth_span = (db[0][1] - db[0][0])
            .hypot(db[1][1] - db[1][0])
            .hypot(db[2][1] - db[2][0])
            .max(1.0);
        let inv_sz = (2.0 * depth_span) as f32;
        let [cx, cy, cz] = self.world_center;

        let right = [cos_yaw as f32, (-sin_yaw) as f32, 0.0_f32];
        let up = [
            (sin_yaw * sin_pitch) as f32,
            (cos_yaw * sin_pitch) as f32,
            cos_pitch as f32,
        ];
        let fwd = [
            (sin_yaw * cos_pitch) as f32,
            (cos_yaw * cos_pitch) as f32,
            (-sin_pitch) as f32,
        ];

        let origin = [
            cx as f32 - fwd[0] * (0.5 * inv_sz),
            cy as f32 - fwd[1] * (0.5 * inv_sz),
            cz as f32 - fwd[2] * (0.5 * inv_sz),
            0.0,
        ];
        let right_ndc = [right[0] * inv_sx, right[1] * inv_sx, right[2] * inv_sx, 0.0];
        let up_ndc = [up[0] * inv_sy, up[1] * inv_sy, up[2] * inv_sy, 0.0];
        let fwd_ndc = [fwd[0] * inv_sz, fwd[1] * inv_sz, fwd[2] * inv_sz, 0.0];
        (origin, right_ndc, up_ndc, fwd_ndc)
    }

    /// 无界直线和射线使用完整绘制范围，轴和参考平面使用内部范围。
    pub fn clip_line(self, start: [f64; 3], end: [f64; 3], ray: bool) -> Option<[[f64; 3]; 2]> {
        let delta = std::array::from_fn::<_, 3, _>(|axis| end[axis] - start[axis]);
        if delta == [0.0; 3] {
            return None;
        }
        let mut first = if ray { 0.0 } else { f64::NEG_INFINITY };
        let mut last = f64::INFINITY;
        for axis in 0..3 {
            let [min, max] = self.bounds[axis];
            let padding = (max - min) * 0.25;
            let low = min - padding;
            let high = max + padding;
            if delta[axis] == 0.0 {
                if !(low..=high).contains(&start[axis]) {
                    return None;
                }
                continue;
            }
            let a = (low - start[axis]) / delta[axis];
            let b = (high - start[axis]) / delta[axis];
            first = first.max(a.min(b));
            last = last.min(a.max(b));
        }
        (first <= last && first.is_finite() && last.is_finite()).then(|| {
            [first, last].map(|t| std::array::from_fn(|axis| start[axis] + delta[axis] * t))
        })
    }
}
