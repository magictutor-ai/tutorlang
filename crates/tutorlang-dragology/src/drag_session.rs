use tutorlang_ir::{ModelState, SceneTree};

use crate::operator_tree::{D2DragFrame, DragContext, GrabProjector, OpNode};

pub const MAX_CHAINS_PER_FRAME: usize = 4;

/// 单次指针拖拽会话：在按下时构建递归 `OpNode` 算子树，在移动时实时求解并支持自动链式切换。
#[derive(Clone, Debug)]
pub struct DragSession {
    ctx: DragContext,
    root: OpNode,
    last_frame: D2DragFrame,
}

impl DragSession {
    /// 启动拖拽：根据命中节点的 `DragSpec` 构建递归算子树并锁定精确局部抓点。
    pub fn begin<F>(
        dragged_id: &str,
        pointer_world: [f64; 2],
        current_state: &ModelState,
        current_tree: &SceneTree,
        mut eval_render: F,
    ) -> anyhow::Result<Self>
    where
        F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
    {
        let (hit, world_tf) = current_tree
            .get_with_world_transform(dragged_id)
            .ok_or_else(|| anyhow::anyhow!("未在当前场景树中找到可拖拽节点 '{dragged_id}'"))?;
        let spec = hit
            .drag
            .clone()
            .ok_or_else(|| anyhow::anyhow!("节点 '{dragged_id}' 未声明 DragSpec"))?;
        let local_anchor = world_tf.global_to_local(pointer_world);
        let home_pos = world_tf.local_to_global(local_anchor);

        let ctx = DragContext {
            dragged_id: dragged_id.to_owned(),
            local_anchor,
            start_state: current_state.clone(),
            start_tree: current_tree.clone(),
            home_pos,
            projector: None,
        };
        let root = OpNode::build(&spec, &ctx, &mut eval_render)?;

        Ok(Self {
            ctx,
            root,
            last_frame: D2DragFrame {
                tree: current_tree.clone(),
                preview_state: current_state.clone(),
                progress: 0.0,
                gap: 0.0,
                grab_pos: home_pos,
                active_path: "init".to_owned(),
                drop_transition_ms: None,
                branch_transition_ms: None,
                chain_now: None,
            },
        })
    }

    /// 启动 3D 屏幕空间拖拽：使用当前 3D 相机投影器直接在 2D 屏幕像素空间求解，
    /// 原生支持 X/Y/Z 任意轴向、倾斜空间曲面与 3D 平面拖拽且无侧视退化奇点。
    pub fn begin_3d_screen<F>(
        dragged_id: &str,
        current_state: &ModelState,
        current_tree: &SceneTree,
        projector: GrabProjector,
        mut eval_render: F,
    ) -> anyhow::Result<Self>
    where
        F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
    {
        let (hit, world_tf) = current_tree
            .get_with_world_transform(dragged_id)
            .ok_or_else(|| anyhow::anyhow!("未在当前场景树中找到可拖拽节点 '{dragged_id}'"))?;
        let spec = hit
            .drag
            .clone()
            .ok_or_else(|| anyhow::anyhow!("节点 '{dragged_id}' 未声明 DragSpec"))?;
        let home_pos = projector(world_tf.local_to_global_3d([0.0, 0.0, 0.0]));

        let ctx = DragContext {
            dragged_id: dragged_id.to_owned(),
            local_anchor: [0.0, 0.0],
            start_state: current_state.clone(),
            start_tree: current_tree.clone(),
            home_pos,
            projector: Some(projector),
        };
        let root = OpNode::build(&spec, &ctx, &mut eval_render)?;

        Ok(Self {
            ctx,
            root,
            last_frame: D2DragFrame {
                tree: current_tree.clone(),
                preview_state: current_state.clone(),
                progress: 0.0,
                gap: 0.0,
                grab_pos: home_pos,
                active_path: "init".to_owned(),
                drop_transition_ms: None,
                branch_transition_ms: None,
                chain_now: None,
            },
        })
    }

    /// 指针移动时更新拖拽，返回当前帧应渲染的 `SceneTree` 与逻辑预览状态；若触发 `chain_now` 则无缝切换状态并继续拖拽。
    pub fn update<F>(
        &mut self,
        pointer_world: [f64; 2],
        mut eval_render: F,
    ) -> anyhow::Result<D2DragFrame>
    where
        F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
    {
        let mut frame = self.root.eval(pointer_world, &self.ctx, &mut eval_render)?;

        let mut hops = 0usize;
        while hops < MAX_CHAINS_PER_FRAME
            && let Some(chain) = frame.chain_now.clone()
            && frame.preview_state != self.ctx.start_state
        {
            hops += 1;
            let next_state = frame.preview_state.clone();
            let next_tree = eval_render(&next_state)?;
            let next_dragged_id = chain
                .dragged_id
                .unwrap_or_else(|| self.ctx.dragged_id.clone());
            let Some((next_node, next_world_tf)) =
                next_tree.get_with_world_transform(&next_dragged_id)
            else {
                break;
            };
            let Some(next_spec) = next_node.drag.clone() else {
                break;
            };
            let next_home = if let Some(proj) = &self.ctx.projector {
                proj(next_world_tf.local_to_global_3d([
                    self.ctx.local_anchor[0],
                    self.ctx.local_anchor[1],
                    0.0,
                ]))
            } else {
                next_world_tf.local_to_global(self.ctx.local_anchor)
            };
            let next_ctx = DragContext {
                dragged_id: next_dragged_id,
                local_anchor: self.ctx.local_anchor,
                start_state: next_state,
                start_tree: next_tree,
                home_pos: next_home,
                projector: self.ctx.projector.clone(),
            };
            let mut next_root = OpNode::build(&next_spec, &next_ctx, &mut eval_render)?;
            let next_frame = next_root.eval(pointer_world, &next_ctx, &mut eval_render)?;
            self.ctx = next_ctx;
            self.root = next_root;
            frame = next_frame;
        }

        self.last_frame = frame.clone();
        Ok(frame)
    }

    /// 返回上一帧结果（用于松手时读取 `drop_transition_ms` 与释放瞬间 `tree`）。
    pub fn last_frame(&self) -> &D2DragFrame {
        &self.last_frame
    }

    /// 结束拖拽，提交吸附后的最终逻辑状态与目标场景树。
    pub fn finish<F>(self, mut eval_render: F) -> anyhow::Result<(ModelState, SceneTree)>
    where
        F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
    {
        let final_state = self.last_frame.preview_state;
        let final_tree = eval_render(&final_state)?;
        Ok((final_state, final_tree))
    }
}

#[cfg(test)]
#[path = "drag_session_tests.rs"]
mod tests;
