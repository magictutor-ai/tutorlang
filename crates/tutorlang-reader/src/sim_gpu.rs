/// 探测当前进程是否具备可用的 wgpu GPU 核心设备（供 `reader_view` 判断是否启用 120Hz `sim_gpu_canvas` 通道）。
pub(crate) fn sim_gpu() -> Option<()> {
    crate::gpu_surface::gpu_core().map(|_| ())
}
