pub mod bridge;
pub mod caption_splitter;
#[cfg(not(target_arch = "wasm32"))]
pub mod cdp;
pub mod color;
pub mod document;
#[cfg(feature = "nsh-module")]
pub mod files;
pub mod fonts;
#[cfg(not(target_arch = "wasm32"))]
mod gpu_surface;
pub mod icons;
pub mod inspect;
mod narration;
pub mod narration_bar;
mod native_tts;
pub mod reader;
pub mod reader_state;
pub mod reader_view;
mod scene_2d;
mod scene_3d;
mod scene_lowering;
pub mod scene_renderer;
pub mod sim_3d;
pub mod sim_engine;
#[cfg(not(target_arch = "wasm32"))]
mod sim_gpu;
pub mod sim_matter;
#[cfg(not(target_arch = "wasm32"))]
mod sim_matter_3d;
pub mod sim_matter_law;
pub mod sim_plan_executor;
pub mod tex;

pub use crate::bridge::{TutorLangSessionHandle, TutorTexHandle};
pub use crate::reader_view::{
    TutorGateEvent, TutorHitKind, TutorLayoutSnapshot, TutorNarrationEvent, TutorNormalizedRect,
    TutorPlayer, TutorPlayerEvent, TutorPlayerProps, TutorRegionKind, TutorSurfaceRegion,
    TutorTextBlockLayout,
};

/// 当作为 `nsh.json` 的 `"rust"` 入口构建时，导出 `tutorlang/player` 模块给 TSX Studio。
#[cfg(feature = "nsh-module")]
#[nsh_core::prelude::native_module("tutorlang/player")]
fn native(registry: &mut nsh_core::prelude::Registry) {
    registry
        .register::<TutorPlayer>()
        .class::<TutorLangSessionHandle>()
        .class::<TutorTexHandle>()
        .module::<files::TutorFiles>();
}
