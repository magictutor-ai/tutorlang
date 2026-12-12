use tutorlang::TutorLangSession;
use tutorlang_reader::sim_plan_executor::{DispatchBackend, ScenePlanRuntime};

/// 辅助函数：全量编译单场景 Phase 3 脚本并构建无头 `ScenePlanRuntime`。
fn compile_runtime(src: &str) -> ScenePlanRuntime {
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(src);
    assert!(
        res.diagnostics.is_empty(),
        "期望脚本编译无报错，实际诊断: {:?}",
        res.diagnostics
    );
    let plans = sess.scene_plans();
    assert_eq!(plans.len(), 1, "期望恰好编译出 1 个 ScenePlan");
    ScenePlanRuntime::from_compiled(plans.values().next().unwrap().clone())
        .expect("ScenePlanRuntime 初始化失败")
}

/// 辅助函数：断言脚本在编译 / 安装期即报错（绝不静默通过到运行期）。
fn assert_compile_error(src: &str, expected_substr: &str, label: &str) {
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(src);
    assert!(
        !res.diagnostics.is_empty(),
        "负例 [{label}] 必须在推进前报错，实际零诊断"
    );
    let joined: String = res
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(
        joined.contains(expected_substr),
        "负例 [{label}] 报错信息缺少 `{expected_substr}`，实际: {joined}"
    );
}

// =============================================================================
// 最小契约程序 1：积分语义与算子排序（RK2 并发求和 = 1.22；Split 顺序 3 vs 4）
// =============================================================================

#[test]
fn contract_1_integration_and_ordering() {
    // 1. x(0) = 1，两条 rule.rate 均返回 x，同组 RK2 中点 dt=0.1 -> 精确 1.22
    let rk2_src = r#"
sc = scene()
s = sc.state(domain.scalar(), x=1.0)
r1 = rule.rate(s, lambda st: {"x": st.x})
r2 = rule.rate(s, lambda st: {"x": st.x})
sc.evolve(plan.group(r1, r2, integrator="rk2"), dt=0.1)
"#;
    let mut rt = compile_runtime(rk2_src);
    rt.step_tick(1.0).unwrap();
    let x1 = rt.scalars["s"].values[0];
    assert!(
        (x1 - 1.22).abs() < 1e-12,
        "双 rule.rate 同组 RK2 中点应精确等于 1.22，实际 {x1}"
    );
    assert_eq!(rt.tick, 1);
    assert!((rt.sim_time - 0.1).abs() < 1e-12);

    // 2. 两条离散 rule.step（*2 与 +1）在 plan.split 下顺序不同给出 3 vs 4，且时钟仅增 1*dt
    let split_a = r#"
sc = scene()
s = sc.state(domain.scalar(), x=1.0)
mul2 = rule.step(s, lambda st: {"x": st.x * 2.0})
add1 = rule.step(s, lambda st: {"x": st.x + 1.0})
sc.evolve(plan.split(mul2, add1), dt=0.25)
"#;
    let split_b = r#"
sc = scene()
s = sc.state(domain.scalar(), x=1.0)
mul2 = rule.step(s, lambda st: {"x": st.x * 2.0})
add1 = rule.step(s, lambda st: {"x": st.x + 1.0})
sc.evolve(plan.split(add1, mul2), dt=0.25)
"#;
    let mut ra = compile_runtime(split_a);
    let mut rb = compile_runtime(split_b);
    ra.step_tick(1.0).unwrap();
    rb.step_tick(1.0).unwrap();
    assert!((ra.scalars["s"].values[0] - 3.0).abs() < 1e-12);
    assert!((rb.scalars["s"].values[0] - 4.0).abs() < 1e-12);
    assert_eq!(ra.tick, 1);
    assert!((ra.sim_time - 0.25).abs() < 1e-12);
    assert_eq!(rb.tick, 1);
    assert!((rb.sim_time - 0.25).abs() < 1e-12);
}

// =============================================================================
// 最小契约程序 2：各向异性 3D 物理度量（CPU & Metal WGSL 一致）+ 跨场三线性采样与 z 分量
// =============================================================================

#[test]
fn contract_2_metric_and_cross_field_3d() {
    // 各向异性 3D 网格：hx = 0.25, hy = 0.5, hz = 1.0；f = x^2 + y^2 + z^2 -> ∇²f = 6.0
    let lap_src = r#"
sc = scene()
g = sc.state(
    domain.grid((8, 8, 8), x=(0.0, 2.0), y=(0.0, 4.0), z=(0.0, 8.0), edges="clamp"),
    f=lambda p: p.x * p.x + p.y * p.y + p.z * p.z,
    out=0.0,
)
lap_rule = rule.rate(g, lambda s: {"out": s.f.lap()}, integrator="euler")
m_center = g.measure("out", reduce="value", at=(1.125, 2.25, 4.5))
sc.evolve(lap_rule, dt=1.0)
"#;
    // CPU 基准
    let mut rt_cpu = compile_runtime(lap_src);
    rt_cpu.set_allow_gpu(false);
    rt_cpu.step_tick(1.0).unwrap();
    let cpu_val = rt_cpu.evaluate_measure("m_center").unwrap();
    assert!(
        (cpu_val - 6.0).abs() < 1e-3,
        "CPU 各向异性 3D 物理拉普拉斯应为 6.0，实际 {cpu_val}"
    );

    // Metal GPU WGSL 路径（在 macOS 上必须真实命中 GPU 并与 CPU 一致）
    let mut rt_gpu = compile_runtime(lap_src);
    rt_gpu.set_allow_gpu(true);
    rt_gpu.step_tick(1.0).unwrap();
    let gpu_val = rt_gpu.evaluate_measure("m_center").unwrap();
    assert!(
        (gpu_val - 6.0).abs() < 1e-3,
        "GPU WGSL 各向异性 3D 物理拉普拉斯应为 6.0，实际 {gpu_val}"
    );
    assert!(
        (gpu_val - cpu_val).abs() < 1e-3,
        "CPU ({cpu_val}) 与 GPU WGSL ({gpu_val}) 物理拉普拉斯不一致"
    );
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    assert!(
        rt_gpu
            .dispatch_log
            .iter()
            .any(|e| e.backend == DispatchBackend::Gpu),
        "macOS 上纯单场网格规则必须命中 DispatchBackend::Gpu"
    );

    // 3D 跨场仿射三线性采样（含向量 .z 分量）精确验证
    let cross_src = r#"
sc = scene()
src_g = sc.state(
    domain.grid((6, 6, 6), x=(0.0, 3.0), y=(0.0, 6.0), z=(0.0, 12.0), edges="clamp"),
    phi=lambda p: 2.0 * p.x + 3.0 * p.y + 4.0 * p.z + 1.0,
    vz=lambda p: 0.5 * p.x - 0.25 * p.y + 1.5 * p.z,
)
probe = sc.state(domain.scalar(), val_phi=0.0, val_z=0.0)
sample_r = rule.step(probe, lambda s: {
    "val_phi": src_g.phi.sample((1.1, 2.7, 5.4)),
    "val_z": src_g.vz.sample((1.1, 2.7, 5.4)),
})
sc.evolve(sample_r, dt=0.1)
"#;
    let mut rt_cross = compile_runtime(cross_src);
    rt_cross.step_tick(1.0).unwrap();
    let expected_phi = 2.0 * 1.1 + 3.0 * 2.7 + 4.0 * 5.4 + 1.0;
    let expected_z = 0.5 * 1.1 - 0.25 * 2.7 + 1.5 * 5.4;
    let got_phi = rt_cross.scalars["probe"].values[0];
    let got_z = rt_cross.scalars["probe"].values[1];
    assert!(
        (got_phi - expected_phi).abs() < 1e-3,
        "3D 跨场三线性采样 phi 期望 {expected_phi}，实际 {got_phi}"
    );
    assert!(
        (got_z - expected_z).abs() < 1e-3,
        "3D 跨场三线性采样 z 分量期望 {expected_z}，实际 {got_z}"
    );
}

// =============================================================================
// 最小契约程序 3：所有权、载体完备性（0D + CSR 图）、流式等价与全部 7 类编译期负例诊断
// =============================================================================

#[test]
fn contract_3_ownership_carriers_and_negative_diagnostics() {
    // 1. 0D 耦合振子 + 4 节点 CSR 小图 + 同名 input/state 隔离
    let base_body = r#"
sc = scene()
x = sc.input(2.5, min=0.5, max=5.0)
osc = sc.state(domain.scalar(), x=1.0, v=0.0)
n0 = node(at=(0, 0), u=1.0)
n1 = node(at=(1, 0), u=0.0)
n2 = node(at=(1, 1), u=0.0)
n3 = node(at=(0, 1), u=0.0)
net = sc.state(
    domain.graph([n0, n1, n2, n3], [edge(a=n0, b=n1), edge(a=n1, b=n2), edge(a=n2, b=n3), edge(a=n3, b=n0)]),
    u=0.0,
)
osc_r = rule.rate(osc, lambda s: {"x": s.v, "v": -x * s.x})
net_r = rule.rate(net, lambda s: {"u": 0.4 * (s.mean(lambda nb: nb.u) - s.u)})
sc.evolve(plan.group(osc_r, net_r, integrator="rk2"), dt=0.02)
"#;
    // 无视图 vs 双视图 vs 分块流式加载 -> 产生完全一致的物理步结果
    let two_views_src = format!(
        "{base_body}\nv1 = sc.view(x=(-2, 2), y=(-2, 2))\nv2 = sc.view(x=(-2, 2), y=(-2, 2))\n"
    );

    let mut rt_headless = compile_runtime(base_body);
    let mut rt_two_views = compile_runtime(&two_views_src);

    let mut stream_sess = TutorLangSession::new();
    for line in base_body.lines() {
        let _ = stream_sess.push_chunk(&format!("{line}\n"));
    }
    let fin = stream_sess.finish();
    assert!(
        fin.diagnostics.is_empty(),
        "流式执行不应报错: {:?}",
        fin.diagnostics
    );
    let mut rt_stream =
        ScenePlanRuntime::from_compiled(stream_sess.scene_plans().values().next().unwrap().clone())
            .unwrap();

    rt_headless.step_ticks(20, 1.0).unwrap();
    rt_two_views.step_ticks(20, 1.0).unwrap();
    rt_stream.step_ticks(20, 1.0).unwrap();

    // 验证同名 input `x` 保持 2.5，未被 osc.x 污染，且三路执行逐 bit 一致
    assert!((rt_headless.inputs["x"] - 2.5).abs() < 1e-12);
    assert_eq!(rt_headless.tick, 20);
    assert_eq!(rt_two_views.tick, 20);
    assert_eq!(rt_stream.tick, 20);
    for i in 0..2 {
        assert!(
            (rt_headless.scalars["osc"].values[i] - rt_two_views.scalars["osc"].values[i]).abs()
                < 1e-12
        );
        assert!(
            (rt_headless.scalars["osc"].values[i] - rt_stream.scalars["osc"].values[i]).abs()
                < 1e-12
        );
    }
    // CSR 图节点 0 能量向邻居扩散且总和守恒（通道 0 为 u）
    let net_gr = &rt_headless.graphs["net"];
    let net_u = &net_gr.cur_nodes[..net_gr.n_nodes];
    let u_sum: f32 = net_u.iter().sum();
    assert!(
        (u_sum - 1.0).abs() < 1e-4,
        "无向环图扩散总质量应守恒于 1.0，实际 {u_sum}"
    );
    assert!(
        net_u[0] < 0.95 && net_u[1] > 0.02,
        "图扩散应真实发生: {net_u:?}"
    );

    // 2. 全部 7 类编译期负例诊断（必须在推进前报错）
    // (a) 重复安装同一规则
    assert_compile_error(
        r#"
sc = scene()
s = sc.state(domain.scalar(), x=1.0)
r = rule.rate(s, lambda st: {"x": st.x})
sc.evolve(plan.split(r, r), dt=0.1)
"#,
        "重复安装",
        "duplicate_rule_install",
    );

    // (b) 重复安装同一具名接触事件
    assert_compile_error(
        r#"
sc = scene()
gas = sc.state(domain.points(4, x=(-1, 1), y=(-1, 1), init_T=1.0))
wall = body(rect(w=2, h=0.2), at=(0, 0), fixed=True)
mech = sc.state(domain.bodies([wall]))
hit = rule.contact(gas, mech[wall])
sc.evolve(plan.split(hit, hit), dt=0.05)
"#,
        "重复安装",
        "duplicate_contact_event",
    );

    // (c) plan.group 内两条离散 step 非法双写同一通道
    assert_compile_error(
        r#"
sc = scene()
s = sc.state(domain.scalar(), x=1.0)
a = rule.step(s, lambda st: {"x": st.x + 1.0})
b = rule.step(s, lambda st: {"x": st.x * 2.0})
sc.evolve(plan.group(a, b), dt=0.1)
"#,
        "同时写通道",
        "illegal_dual_step_write",
    );

    // (d) plan.group 内混排 step 与 rate 交叉读写同一通道
    assert_compile_error(
        r#"
sc = scene()
s = sc.state(domain.scalar(), x=1.0, y=1.0)
st_r = rule.step(s, lambda st: {"x": st.x + 1.0})
rt_r = rule.rate(s, lambda st: {"y": st.x})
sc.evolve(plan.group(st_r, rt_r), dt=0.1)
"#,
        "交叉读写",
        "mixed_step_rate_cross_rw",
    );

    // (e) 显式 rule.rate 写入 unknown(...) 求解器专属通道
    assert_compile_error(
        r#"
sc = scene()
flow = sc.state(domain.grid((8, 8), x=(0, 1), y=(0, 1)), p=unknown(0.0))
bad = rule.rate(flow, lambda s: {"p": 1.0})
sc.evolve(bad, dt=0.01)
"#,
        "unknown",
        "write_unknown_channel",
    );

    // (f) 跨场景引用另一场景的输入或状态
    assert_compile_error(
        r#"
sc1 = scene()
k = sc1.input(1.0)
sc2 = scene()
s = sc2.state(domain.scalar(), x=1.0)
bad = rule.rate(s, lambda st: {"x": k * st.x})
sc2.evolve(bad, dt=0.1)
"#,
        "跨场景",
        "cross_scene_ref",
    );

    // (g) 观测未安装的 ContactEvent
    assert_compile_error(
        r#"
sc = scene()
gas = sc.state(domain.points(4, x=(-1, 1), y=(-1, 1), init_T=1.0))
wall = body(rect(w=2, h=0.2), at=(0, 0), fixed=True)
mech = sc.state(domain.bodies([wall]))
hit = rule.contact(gas, mech[wall])
p = hit.measure("pressure", side="-y", window=0.25)
sc.evolve(rule.force(gas, gravity=(0, -1)), dt=0.05)
"#,
        "未安装",
        "observe_uninstalled_contact",
    );
}

// =============================================================================
// 黄金试金石 1（新）：双场并发热交换（多边独立、热更零重编译、重叠/枯竭/零速/反序严格守恒）
// =============================================================================

#[test]
fn golden_1_dual_field_thermal_exchange() {
    // 1. 左右不重叠双场 + 扩散 + 独立滑块热更新
    let src = r#"
sc = scene()
k_left = sc.input(2.2, min=0.0, max=6.0)
k_right = sc.input(2.2, min=0.0, max=6.0)
alpha = sc.input(0.05, min=0.0, max=0.2)

gas = sc.state(domain.points(48, x=(-4.0, 4.0), y=(-2.0, 2.0), init_T=3.5, seed=42))
left = sc.state(domain.grid((16, 16), x=(-4.0, 0.0), y=(-2.0, 2.0), edges="clamp"), T=0.5)
right = sc.state(domain.grid((16, 16), x=(0.0, 4.0), y=(-2.0, 2.0), edges="clamp"), T=0.5)

ex_l = rule.exchange(
    kinetic_energy(gas),
    thermal_energy(left.T, cv_density=6.0),
    at=cell_at(left, gas.pos, oob="none"),
    coeff=k_left,
)
ex_r = rule.exchange(
    kinetic_energy(gas),
    thermal_energy(right.T, cv_density=6.0),
    at=cell_at(right, gas.pos, oob="none"),
    coeff=k_right,
)
diff_l = rule.rate(left, lambda s: {"T": alpha * s.T.lap()}, integrator="euler")
diff_r = rule.rate(right, lambda s: {"T": alpha * s.T.lap()}, integrator="euler")

sc.evolve(
    plan.split(
        rule.force(gas, mie_eps=0.02),
        plan.group(ex_l, ex_r),
        diff_l,
        diff_r,
    ),
    dt=0.012,
)
"#;
    let mut rt = compile_runtime(src);
    let total_energy = |r: &ScenePlanRuntime| -> f64 {
        let k = r.points["gas"].total_kinetic_energy();
        let el = r.grids["left"].thermal_energy_sum(0, 6.0);
        let er = r.grids["right"].thermal_energy_sum(0, 6.0);
        k + el + er
    };
    let e0 = total_energy(&rt);
    let mut max_rel_err = 0.0_f64;

    rt.step_ticks(15, 1.0).unwrap();
    let e_mid = total_energy(&rt);
    max_rel_err = max_rel_err.max((e_mid - e0).abs() / e0.max(1e-9));

    let compiles_after_warmup = rt.pipeline_compile_count;
    let ledgers: Vec<_> = rt.exchange_ledgers.values().cloned().collect();
    assert_eq!(ledgers.len(), 2, "应有 2 条独立热交换边账本");
    assert!(
        ledgers.iter().all(|l| l.total_delivered.abs() > 1e-3),
        "双边开启时左右两场均应有非零能量通量: {ledgers:?}"
    );

    // 仅关闭 k_left = 0.0 -> 左侧单步通量精确归零，右侧持续传热，且零重编译！
    rt.set_input("k_left", 0.0);
    rt.set_input("alpha", 0.08);
    let mut left_id = String::new();
    let mut right_id = String::new();
    for r in &rt.compiled.spec.rules {
        if let tutorlang::RuleDeclSpec::Exchange {
            rule_id,
            coeff_input,
            ..
        } = r
        {
            if coeff_input.as_deref() == Some("k_left") {
                left_id = rule_id.clone();
            } else if coeff_input.as_deref() == Some("k_right") {
                right_id = rule_id.clone();
            }
        }
    }
    for _ in 0..10 {
        rt.step_tick(1.0).unwrap();
        let err = (total_energy(&rt) - e0).abs() / e0.max(1e-9);
        max_rel_err = max_rel_err.max(err);
    }
    assert_eq!(
        rt.pipeline_compile_count, compiles_after_warmup,
        "热更新滑块参数绝不能触发管线重编译"
    );
    assert!(
        rt.exchange_ledgers[&left_id].last_tick_delivered.abs() < 1e-12,
        "关闭 k_left 后左场通量必须归零"
    );
    assert!(
        rt.exchange_ledgers[&right_id].last_tick_delivered.abs() > 1e-4,
        "关闭 k_left 后右场必须继续传热"
    );
    assert!(
        max_rel_err < 1e-3,
        "独立双场热交换总能量相对漂移超标: {max_rel_err}"
    );

    // 2. 重叠双场 + 供体枯竭 + 声明反序等价 + 零速粒子吸热
    let make_overlap = |reverse_edges: bool| {
        let group_expr = if reverse_edges {
            "plan.group(ex_b, ex_a)"
        } else {
            "plan.group(ex_a, ex_b)"
        };
        format!(
            r#"
sc = scene()
gas = sc.state(domain.points(12, x=(-1.0, 1.0), y=(-1.0, 1.0), init_T=0.0, seed=7))
ga = sc.state(domain.grid((4, 4), x=(-1.0, 1.0), y=(-1.0, 1.0)), T=2.5)
gb = sc.state(domain.grid((4, 4), x=(-1.0, 1.0), y=(-1.0, 1.0)), T=1.5)
ex_a = rule.exchange(kinetic_energy(gas), thermal_energy(ga.T, cv_density=1.0), at=cell_at(ga, gas.pos), coeff=25.0)
ex_b = rule.exchange(kinetic_energy(gas), thermal_energy(gb.T, cv_density=1.0), at=cell_at(gb, gas.pos), coeff=25.0)
sc.evolve({group_expr}, dt=0.1)
"#
        )
    };
    let mut r_ab = compile_runtime(&make_overlap(false));
    let mut r_ba = compile_runtime(&make_overlap(true));
    let e_ov_0 = r_ab.points["gas"].total_kinetic_energy()
        + r_ab.grids["ga"].thermal_energy_sum(0, 1.0)
        + r_ab.grids["gb"].thermal_energy_sum(0, 1.0);
    // 第 1 步即触发供体枯竭比例限幅 + 零速粒子确定性吸热
    r_ab.step_tick(1.0).unwrap();
    r_ba.step_tick(1.0).unwrap();

    // 零速粒子成功从热场吸热、无负温、总能量严格守恒、反序结果一致
    let k_ab = r_ab.points["gas"].total_kinetic_energy();
    let k_ba = r_ba.points["gas"].total_kinetic_energy();
    assert!(
        k_ab > 1.0,
        "零速粒子在供体枯竭单步应从重叠热场吸热升温，实际 K={k_ab}"
    );
    assert!(
        (k_ab - k_ba).abs() < 1e-6,
        "全阶段快照结算必须与交换边声明顺序无关: {k_ab} vs {k_ba}"
    );
    let e_ov_1 = k_ab
        + r_ab.grids["ga"].thermal_energy_sum(0, 1.0)
        + r_ab.grids["gb"].thermal_energy_sum(0, 1.0);
    assert!(
        (e_ov_1 - e_ov_0).abs() / e_ov_0 < 1e-4,
        "重叠/枯竭/零速吸热场景总能量必须严格守恒: E0={e_ov_0}, E1={e_ov_1}"
    );
    assert!(
        r_ab.grids["ga"].buf.iter().all(|&v| v >= -1e-6)
            && r_ab.grids["gb"].buf.iter().all(|&v| v >= -1e-6),
        "供体枯竭限幅后禁止出现负温度"
    );
}

// =============================================================================
// 黄金试金石 2（新）：洛伦兹力跨场采样（恒 E 精确加速 + 纯 B 回旋半径/二阶收敛 + 同名通道源隔离）
// =============================================================================

#[test]
fn golden_2_lorentz_cross_field_sampling() {
    // 1. 恒定电场 E = (2.0, -1.0)：a = q E / m
    let e_src = r#"
sc = scene()
em = sc.state(domain.grid((8, 8), x=(-5.0, 5.0), y=(-5.0, 5.0)), Ex=2.0, Ey=-1.0)
ions = sc.state(
    domain.points(1, x=(-5.0, 5.0), y=(-5.0, 5.0), species=species(mass=2.0, charge=3.0, sigma=0.05), init_T=0.0),
)
f_e = rule.force(ions, lambda i: (i.q * em.Ex.sample(i.pos), i.q * em.Ey.sample(i.pos)))
sc.evolve(f_e, dt=0.05)
"#;
    let mut rt_e = compile_runtime(e_src);
    rt_e.points.get_mut("ions").unwrap().pos[0] = [0.0, 0.0, 0.0];
    rt_e.points.get_mut("ions").unwrap().vel[0] = [0.0, 0.0, 0.0];
    rt_e.step_ticks(10, 1.0).unwrap();
    let t_tot = 0.5;
    let expected_vx = (3.0 * 2.0 / 2.0) * t_tot;
    let expected_vy = (3.0 * -1.0 / 2.0) * t_tot;
    let v = rt_e.points["ions"].vel[0];
    assert!(
        (v[0] - expected_vx).abs() < 1e-5 && (v[1] - expected_vy).abs() < 1e-5,
        "恒定电场加速度 qE/m 失准: got={v:?}, expected=({expected_vx}, {expected_vy})"
    );

    // 2. 纯均匀磁场 Bz = 2.0：电荷变号偏转反向、解析回旋半径 R = m|v|/(|q|B)、步长减半二阶收敛
    let run_cyclotron = |charge: f64, dt: f64, n_steps: usize| -> ([f64; 3], [f64; 3], f64) {
        let src = format!(
            r#"
sc = scene()
em = sc.state(domain.grid((8, 8), x=(-6.0, 6.0), y=(-6.0, 6.0)), Bz=2.0)
ions = sc.state(
    domain.points(1, x=(-6.0, 6.0), y=(-6.0, 6.0), species=species(mass=1.5, charge={charge}, sigma=0.05), init_T=0.0),
)
f_b = rule.force(ions, lambda i: (
    i.q * i.vel.y * em.Bz.sample(i.pos),
    -i.q * i.vel.x * em.Bz.sample(i.pos),
))
sc.evolve(f_b, dt={dt})
"#
        );
        let mut rt = compile_runtime(&src);
        // R = m * v0 / (|q| * B) = 1.5 * 2.0 / (1.0 * 2.0) = 1.5；圆心在 (0, -sign(q)*R)
        rt.points.get_mut("ions").unwrap().pos[0] = [0.0, 0.0, 0.0];
        rt.points.get_mut("ions").unwrap().vel[0] = [2.0, 0.0, 0.0];
        let mut max_r_err = 0.0_f64;
        let r_exact = 1.5 * 2.0 / (charge.abs() * 2.0);
        let cy = if charge > 0.0 { -r_exact } else { r_exact };
        for _ in 0..n_steps {
            rt.step_tick(1.0).unwrap();
            let p = rt.points["ions"].pos[0];
            let r_cur = p[0].hypot(p[1] - cy);
            max_r_err = max_r_err.max((r_cur - r_exact).abs());
        }
        let p = rt.points["ions"].pos[0];
        let v = rt.points["ions"].vel[0];
        (p, v, max_r_err)
    };

    // t_end = 0.4s: dt=0.04 (10 steps) vs dt=0.02 (20 steps) vs analytic
    let omega: f64 = 2.0 / 1.5; // qB/m
    let t_end: f64 = 0.4;
    let r_exact: f64 = 1.5;
    let x_exact = r_exact * (omega * t_end).sin();
    let y_exact = -r_exact * (1.0 - (omega * t_end).cos());

    let (p_pos_coarse, _, _) = run_cyclotron(1.0, 0.04, 10);
    let (p_pos_fine, _, max_r_err) = run_cyclotron(1.0, 0.02, 20);
    let (p_neg_fine, _, _) = run_cyclotron(-1.0, 0.02, 20);

    // 电荷变号偏转方向严格相反
    assert!(
        p_pos_fine[1] < -0.1 && p_neg_fine[1] > 0.1 && (p_pos_fine[1] + p_neg_fine[1]).abs() < 1e-6,
        "电荷变号偏转方向必须严格镜像: q+={p_pos_fine:?}, q-={p_neg_fine:?}"
    );
    // 回旋半径精度
    assert!(
        max_r_err < 0.01,
        "解析回旋半径偏差过大: max_r_err={max_r_err}"
    );
    // 步长减半呈二阶收敛（err_coarse / err_fine >= 3.5）
    let err_coarse = (p_pos_coarse[0] - x_exact).hypot(p_pos_coarse[1] - y_exact);
    let err_fine = (p_pos_fine[0] - x_exact).hypot(p_pos_fine[1] - y_exact);
    let conv_ratio = err_coarse / err_fine.max(1e-12);
    assert!(
        conv_ratio > 3.5,
        "洛伦兹力显式中点 RK2 步长减半应呈 2 阶收敛 (>3.5x)，实际 ratio={conv_ratio:.2} (coarse={err_coarse:.6}, fine={err_fine:.6})"
    );

    // 3. 两个不同源网格包含同名通道 F（时空变化且分量不等）：精确命中源网格、分量与当前 tick
    let multi_src = r#"
sc = scene()
g1 = sc.state(domain.grid((6, 6), x=(0.0, 2.0), y=(0.0, 2.0)), F=lambda p: 1.0 + p.x)
g2 = sc.state(domain.grid((6, 6), x=(0.0, 2.0), y=(0.0, 2.0)), F=lambda p: 10.0 + 2.0 * p.y)
r_g2 = rule.rate(g2, lambda s: {"F": 5.0}, integrator="euler")
ions = sc.state(
    domain.points(1, x=(0.0, 2.0), y=(0.0, 2.0), species=species(mass=1.0, charge=1.0, sigma=0.05), init_T=0.0),
)
f_comb = rule.force(ions, lambda i: (g1.F.sample(i.pos), g2.F.sample(i.pos)))
sc.evolve(plan.split(r_g2, f_comb), dt=0.1)
"#;
    let mut rt_m = compile_runtime(multi_src);
    rt_m.points.get_mut("ions").unwrap().pos[0] = [0.8, 0.6, 0.0];
    rt_m.points.get_mut("ions").unwrap().vel[0] = [0.0, 0.0, 0.0];
    rt_m.step_tick(1.0).unwrap();
    // g1.F(0.8, 0.6) = 1.8；g2.F 在 r_g2 后为 10 + 1.2 + 0.5 = 11.7 -> 粒子 vy 应约为 11.7 * 0.1 = 1.17，vx 约 1.8 * 0.1 = 0.18
    let vm = rt_m.points["ions"].vel[0];
    assert!(
        (vm[0] - 0.18).abs() < 0.03 && (vm[1] - 1.17).abs() < 0.05,
        "同名通道跨源网格/时变采样失准: got={vm:?}, expected≈(0.18, 1.17)"
    );
}

// =============================================================================
// 黄金试金石 3（迁移）：水轮流固耦合 FSI（fluid_2d 等价、复合叶片、兼容投影散度、黏性自转衰减）
// =============================================================================

#[test]
fn golden_3_waterwheel_fsi() {
    let make_waterwheel = |use_prelude: bool, inflow_u: f64| {
        let fluid_rule = if use_prelude {
            r#"ns = fluid_2d(
    flow,
    nu=0.008,
    density=1.0,
    inflow=(u_in, 0.0),
    iters=40,
    boundaries=[no_slip(baffle), no_slip(mech[wheel], traction=pressure_load())],
)"#
        } else {
            r#"ns = rule.incompressible(
    flow.vel,
    pressure=flow.p,
    density=1.0,
    iters=40,
    predict=plan.split(diffuse(flow.vel, nu=0.008), advect(flow.vel)),
    boundaries=[inlet("xmin", velocity=(u_in, 0.0)), no_slip(baffle), no_slip(mech[wheel], traction=pressure_load())],
)"#
        };
        format!(
            r#"
sc = scene()
u_in = sc.input({inflow_u}, min=0.0, max=6.0)
flow = sc.state(
    domain.grid((52, 30), x=(-5.0, 5.0), y=(-3.0, 3.0)),
    vel=({inflow_u}, 0.0),
    p=unknown(0.0),
)
baffle = rect(w=2.2, h=2.1, at=(-2.4, 1.35))
wheel = body(
    [rect(w=2.9, h=0.22), rect(w=0.22, h=2.9), circle(r=0.32)],
    at=(0.35, 0.25),
    rot=0.26,
    mass=2.4,
    inertia=1.2,
    damping=0.42,
)
mech = sc.state(domain.bodies([wheel]))
{fluid_rule}
rigid = rule.rigid_dynamics(mech, joints=[joint.pin(wheel, at=(0.35, 0.25))], substeps=2)
sc.evolve(plan.split(ns, rigid), dt=0.018)
"#
        )
    };

    // 1. fluid_2d prelude 与手写 rule.incompressible 等价性验证
    let mut rt_prelude = compile_runtime(&make_waterwheel(true, 3.6));
    let mut rt_manual = compile_runtime(&make_waterwheel(false, 3.6));
    rt_prelude.step_ticks(30, 1.0).unwrap();
    rt_manual.step_ticks(30, 1.0).unwrap();

    let w_pre = rt_prelude.bodies["mech"].get("wheel").unwrap();
    let w_man = rt_manual.bodies["mech"].get("wheel").unwrap();
    assert!(
        (w_pre.rot - w_man.rot).abs() < 1e-9 && (w_pre.omega - w_man.omega).abs() < 1e-9,
        "fluid_2d prelude 必须与手写 rule.incompressible 完全等价: pre=({:.6},{:.6}) vs man=({:.6},{:.6})",
        w_pre.rot,
        w_pre.omega,
        w_man.rot,
        w_man.omega
    );

    // 2. 下半来流冲击复合水轮 -> 产生持续正力矩与逆时针转动（CCW, rot > 0.26 + 0.05），铰链钉死不漂移
    assert!(
        w_pre.rot > 0.31 && w_pre.omega > 0.05,
        "下半来流冲击水轮应逆时针持续旋转 (rot>0.31, omega>0.05)，实际 rot={:.4}, omega={:.4}, tau={:.4}",
        w_pre.rot,
        w_pre.omega,
        w_pre.last_net_torque
    );
    assert!(
        (w_pre.pos[0] - 0.35).hypot(w_pre.pos[1] - 0.25) < 1e-6,
        "joint.pin 必须钉死水轮圆心在 (0.35, 0.25)，实际 {:?}",
        w_pre.pos
    );

    // 3. 兼容投影散度显著下降
    let gr = &rt_prelude.grids["flow"];
    assert!(
        gr.last_div_before_proj > 1e-4 && gr.last_div_after_proj < 0.35 * gr.last_div_before_proj,
        "兼容压力投影应显著压缩速度散度: before={:.6}, after={:.6}",
        gr.last_div_before_proj,
        gr.last_div_after_proj
    );

    // 4. 来流关闭对比（u_in = 0 -> 几乎静止于初角 0.26）
    let mut rt_off = compile_runtime(&make_waterwheel(true, 0.0));
    rt_off.step_ticks(30, 1.0).unwrap();
    let w_off = rt_off.bodies["mech"].get("wheel").unwrap();
    assert!(
        (w_off.rot - 0.26).abs() < 1e-3,
        "关闭来流时水轮应保持静止于初角 0.26，实际 rot={:.6}",
        w_off.rot
    );

    // 5. 自转圆盘黏性衰减单测（newtonian(mu) 产生反向黏性阻尼力矩，角速度单调衰减）
    let disk_src = r#"
sc = scene()
flow = sc.state(
    domain.grid((24, 24), x=(-2.4, 2.4), y=(-2.4, 2.4)),
    vel=(0.0, 0.0),
    p=unknown(0.0),
)
disk = body(circle(r=0.55), at=(0.0, 0.0), mass=1.0, inertia=0.25, damping=0.0)
mech = sc.state(domain.bodies([disk]))
ns = fluid_2d(
    flow,
    nu=0.18,
    density=1.0,
    iters=24,
    boundaries=[no_slip(mech[disk], traction=newtonian(mu=0.35))],
)
rigid = rule.rigid_dynamics(mech, joints=[joint.pin(disk, at=(0.0, 0.0))], substeps=1)
sc.evolve(plan.split(ns, rigid), dt=0.02)
"#;
    let mut rt_disk = compile_runtime(disk_src);
    rt_disk
        .bodies
        .get_mut("mech")
        .unwrap()
        .get_mut("disk")
        .unwrap()
        .omega = 4.0;
    let mut prev_omega = 4.0_f64;
    for step in 0..12 {
        rt_disk.step_tick(1.0).unwrap();
        let d = rt_disk.bodies["mech"].get("disk").unwrap();
        assert!(
            d.last_net_torque < -1e-4,
            "步 {step}: 逆时针自转圆盘在静止黏性流体中应受负向黏性阻力矩，实际 tau={:.6}",
            d.last_net_torque
        );
        assert!(
            d.omega < prev_omega,
            "步 {step}: 圆盘角速度应单调衰减，prev={prev_omega:.6}, cur={:.6}",
            d.omega
        );
        prev_omega = d.omega;
    }
    assert!(
        prev_omega < 3.9,
        "12 步黏性阻尼后角速度应明显下降，实际 {prev_omega:.4}"
    );
}

// =============================================================================
// 黄金试金石 4（迁移）：声辐射压悬浮（移动 2 通道钉死、sample_offset=cells(1.45)、字面量 0.5 精确守卫）
// =============================================================================

#[test]
fn golden_4_acoustic_radiation_pressure() {
    let make_acoustic = |amp_val: f64| {
        format!(
            r#"
sc = scene()
amp = sc.input({amp_val}, min=0.0, max=4.0)
c2 = sc.input(6.0, min=0.1, max=12.0)

wave = sc.state(
    domain.grid((40, 40), x=(-4.0, 4.0), y=(-4.0, 4.0), edges="clamp"),
    u=0.0,
    v=0.0,
)
bead = body(circle(r=0.45), at=(0.0, -1.5), mass=1.0, damping=0.15, lock_x=True, lock_rot=True)
floor = rect(w=8.0, h=0.4, at=(0.0, -3.6))
mech = sc.state(domain.bodies([bead]))

# 驻波声场方程（底端换能器正弦激励 + 顶侧弱阻尼吸收）
wave_r = rule.rate(
    wave,
    lambda s: {{
        "u": s.v,
        "v": c2 * s.u.lap() - 0.12 * s.v + np.where(s.y < -3.2, amp * sin(12.0 * s.t), 0.0),
    }},
    integrator="rk2",
    substeps=2,
)
rad_load = rule.surface_load(
    wave,
    mech[bead],
    pin={{"u": 0.0, "v": 0.0}},
    sample_offset=cells(1.45),
    pressure=lambda s: 0.5 * (s.u * s.u + s.v * s.v),
    scale=26.0,
)
grav = rule.force(mech, gravity=(0.0, -0.6))
floor_hit = rule.contact(mech, floor, restitution=0.2)
rigid = rule.rigid_dynamics(mech, substeps=2)

sc.evolve(plan.split(wave_r, rad_load, grav, rigid, floor_hit), dt=0.03)
"#
        )
    };

    let mut rt_on = compile_runtime(&make_acoustic(2.4));
    let mut rt_off = compile_runtime(&make_acoustic(0.0));

    // 先验证 surface_load 的字面量 0.5 绝未被 c2=0.36 覆盖！
    let sl_id = rt_on
        .compiled
        .spec
        .rules
        .iter()
        .find_map(|r| match r {
            tutorlang::RuleDeclSpec::SurfaceLoad { rule_id, .. } => Some(rule_id.clone()),
            _ => None,
        })
        .unwrap();
    let sl_ssa = &rt_on.compiled.rule_ssas[&sl_id];
    assert!(
        sl_ssa.consts_f64.iter().any(|&v| (v - 0.5).abs() < 1e-12),
        "surface_load 能量密度公式中的字面量 0.5 必须独立保存且不被任何参数覆盖: {:?}",
        sl_ssa.consts_f64
    );

    rt_on.step_ticks(60, 1.0).unwrap();
    rt_off.step_ticks(60, 1.0).unwrap();

    // 计算声场能量 0.5 * sum(u^2 + v^2) * dx * dy
    let acoustic_energy = |r: &ScenePlanRuntime| -> f64 {
        let g = &r.grids["wave"];
        let cells = g.cells();
        let dv = g.cell_volume();
        let mut e = 0.0_f64;
        for i in 0..cells {
            let u = f64::from(g.buf[i]);
            let v = f64::from(g.buf[cells + i]);
            e += 0.5 * (u * u + v * v) * dv;
        }
        e
    };
    let e_on = acoustic_energy(&rt_on);
    let e_off = acoustic_energy(&rt_off);
    assert!(
        e_on > 0.05 && e_off < 1e-6,
        "开启换能器时声场能量应 > 0.05，关闭时趋零: on={e_on:.4}, off={e_off:.6}"
    );

    let y_on = rt_on.bodies["mech"].get("bead").unwrap().pos[1];
    let y_off = rt_off.bodies["mech"].get("bead").unwrap().pos[1];
    assert!(
        y_on - y_off > 0.15,
        "声辐射压必须显著抬升悬浮微珠 (y_on - y_off > 0.15)，实际 y_on={y_on:.4}, y_off={y_off:.4}"
    );
}

// =============================================================================
// 黄金试金石 5（迁移）：单场气热平衡（NVE、init_T=2.2、cv_density=8、严格能量守恒 <1e-3）
// =============================================================================

#[test]
fn golden_5_single_field_thermal_equilibrium() {
    let src = r#"
sc = scene()
gas = sc.state(domain.points(40, x=(-3.0, 3.0), y=(-2.0, 2.0), init_T=2.2, seed=99))
heat = sc.state(domain.grid((18, 12), x=(-3.0, 3.0), y=(-2.0, 2.0), edges="clamp"), T=0.4)

ex = rule.exchange(
    kinetic_energy(gas),
    thermal_energy(heat.T, cv_density=8.0),
    at=cell_at(heat, gas.pos),
    coeff=2.5,
)
diff = rule.rate(heat, lambda s: {"T": 0.08 * s.T.lap()}, integrator="euler")
sc.evolve(plan.split(rule.force(gas, gravity=(0.0, 0.0)), ex, diff), dt=0.015)
"#;
    let mut rt = compile_runtime(src);
    let total_e = |r: &ScenePlanRuntime| -> f64 {
        r.points["gas"].total_kinetic_energy() + r.grids["heat"].thermal_energy_sum(0, 8.0)
    };
    let t_gas_0 = rt.points["gas"].mean_temperature();
    let t_grid_0 = rt.grids["heat"].channel_mean(0);
    let e0 = total_e(&rt);
    let mut max_rel_err = 0.0_f64;

    for _ in 0..50 {
        rt.step_tick(1.0).unwrap();
        let err = (total_e(&rt) - e0).abs() / e0.max(1e-9);
        max_rel_err = max_rel_err.max(err);
    }

    let t_gas_1 = rt.points["gas"].mean_temperature();
    let t_grid_1 = rt.grids["heat"].channel_mean(0);
    assert!(
        t_gas_1 < t_gas_0 - 0.15,
        "高温气体应放热降温: T0={t_gas_0:.4} -> T1={t_gas_1:.4}"
    );
    assert!(
        t_grid_1 > t_grid_0 + 0.02,
        "低温热场应吸热升温: T0={t_grid_0:.4} -> T1={t_grid_1:.4}"
    );
    assert!(
        max_rel_err < 1e-3,
        "绝热 NVE 气热平衡系统总能量漂移必须 < 1e-3，实际 {max_rel_err:.6}"
    );
}

// =============================================================================
// 黄金试金石 6（迁移）：活塞 P-V 做功（加热/冷却、精确 P*A*W=Σ|J_n|、多云双探针、有限质量动能守恒、N>=256 GPU）
// =============================================================================

#[test]
fn golden_6_piston_pv_work() {
    // 1. CPU 活塞 + 双气云 + 双探针 + 精确全窗口冲量恒等式 + epoch 重置隔离
    let make_piston = |count: usize, t_heat: f64, dual_cloud: bool| {
        let extra_cloud = if dual_cloud {
            r#"
gas2 = sc.state(
    domain.points(16, x=(-2.8, 2.8), y=(-3.5, 3.5), spawn_x=(-2.5, 2.5), spawn_y=(-3.2, -0.6), init_T=1.5, seed=202),
)
hit2 = rule.contact(gas2, mech[piston], restitution=0.95)
f_gas2 = rule.force(gas2, gravity=(0.0, -0.2))
th2 = rule.thermostat(gas2, T=T_heat, rate=8.0)
"#
        } else {
            ""
        };
        let plan_expr = if dual_cloud {
            "plan.split(plan.group(f_gas, f_gas2, f_piston), th1, th2, hit1, hit2, rigid)"
        } else {
            "plan.split(plan.group(f_gas, f_piston), th1, hit1, rigid)"
        };
        format!(
            r#"
sc = scene()
T_heat = sc.input({t_heat}, min=0.2, max=8.0)
gas = sc.state(
    domain.points({count}, x=(-2.8, 2.8), y=(-3.5, 3.5), spawn_x=(-2.5, 2.5), spawn_y=(-3.2, -0.5), init_T={t_heat}, seed=101),
)
piston = body(rect(w=5.6, h=0.4), at=(0.0, 0.0), mass=6.0, damping=0.8, lock_x=True, lock_rot=True)
mech = sc.state(domain.bodies([piston]))

f_gas = rule.force(gas, gravity=(0.0, -0.2))
f_piston = rule.force(mech, gravity=(0.0, -1.6))
th1 = rule.thermostat(gas, T=T_heat, rate=8.0)
hit1 = rule.contact(gas, mech[piston], restitution=0.95)
{extra_cloud}
rigid = rule.rigid_dynamics(
    mech,
    joints=[joint.slider(piston, axis=(0.0, 1.0), limits=(-1.6, 2.2))],
    substeps=2,
)
p_probe_a = hit1.measure("pressure", side="-y", window=0.25)
p_probe_b = hit1.measure("pressure", side="-y", window=0.25)

sc.evolve({plan_expr}, dt=0.015)
"#
        )
    };

    let mut rt_hot = compile_runtime(&make_piston(48, 5.0, true));
    let mut rt_cold = compile_runtime(&make_piston(48, 0.35, true));
    rt_hot.set_allow_gpu(false);
    rt_cold.set_allow_gpu(false);

    rt_hot.step_ticks(80, 1.0).unwrap();
    rt_cold.step_ticks(80, 1.0).unwrap();

    let y_hot = rt_hot.bodies["mech"].get("piston").unwrap().pos[1];
    let y_cold = rt_cold.bodies["mech"].get("piston").unwrap().pos[1];
    assert!(
        y_hot > y_cold + 0.3,
        "加热应将活塞推得显著高于冷却状态: y_hot={y_hot:.4}, y_cold={y_cold:.4}"
    );
    assert!(
        (-1.6..=2.2).contains(&y_hot) && (-1.6..=2.2).contains(&y_cold),
        "活塞必须遵守滑槽限位 [-1.6, 2.2]"
    );

    // 验证双探针读取同一 hit1 事件完全一致，且满足全窗口精确恒等式 P * 5.6 * 0.25 = sum(|J_n|)
    let pa = rt_hot.evaluate_measure("p_probe_a").unwrap();
    let pb = rt_hot.evaluate_measure("p_probe_b").unwrap();
    assert!(
        (pa - pb).abs() < 1e-12,
        "双探针读取同一接触事件必须完全一致"
    );
    let ledger1 = &rt_hot.contact_ledgers["hit1"];
    let sum_jn = ledger1.total_impulse_in_window(rt_hot.epoch, Some("-y"), 0.25, rt_hot.sim_time);
    assert!(sum_jn > 0.0, "加热气体应对活塞底面产生非零法向冲量");
    assert!(
        (pa * 5.6 * 0.25 - sum_jn).abs() < 1e-9,
        "全窗口压强恒等式失准: P*A*W={}, sum(|J_n|)={}",
        pa * 5.6 * 0.25,
        sum_jn
    );
    // 第二朵气云 hit2 也有独立事件账本
    assert!(
        rt_hot.contact_ledgers["hit2"].total_commits > 0,
        "第二朵气云也应对同一活塞壁面产生独立接触账本"
    );

    // 验证 epoch 重置隔离：reset 后旧窗口压强严格归零
    let old_epoch = rt_hot.epoch;
    rt_hot.reset().unwrap();
    assert_eq!(rt_hot.epoch, old_epoch + 1);
    assert_eq!(rt_hot.tick, 0);
    let p_after_reset = rt_hot.evaluate_measure("p_probe_a").unwrap();
    assert!(
        p_after_reset.abs() < 1e-12,
        "reset 后旧 epoch 冲量必须完全隔离归零，实际 {p_after_reset}"
    );

    // 2. 有限质量多命中（2 粒子同帧撞击等质量自由活塞，e=1.0）：总动量与总动能严格守恒（杜绝动能翻倍！）
    let multi_hit_src = r#"
sc = scene()
gas = sc.state(
    domain.points(2, x=(-4.0, 4.0), y=(-4.0, 4.0), species=species(mass=1.0, sigma=0.2), init_T=0.0),
)
piston = body(rect(w=4.0, h=0.4), at=(0.0, 0.0), mass=1.0, damping=0.0, lock_x=True, lock_rot=True)
mech = sc.state(domain.bodies([piston]))
hit = rule.contact(gas, mech[piston], restitution=1.0)
sc.evolve(hit, dt=0.05)
"#;
    let mut rt_ke = compile_runtime(multi_hit_src);
    {
        let pts = rt_ke.points.get_mut("gas").unwrap();
        // 两个粒子在同一步穿透活塞底面（y_bottom = -0.2, rad = 0.1 -> 接触临界 y = -0.3）
        pts.pos[0] = [-0.6, -0.26, 0.0];
        pts.vel[0] = [0.0, 3.0, 0.0];
        pts.pos[1] = [0.6, -0.26, 0.0];
        pts.vel[1] = [0.0, 3.0, 0.0];
    }
    let ke_before = rt_ke.points["gas"].total_kinetic_energy()
        + 0.5 * 1.0 * rt_ke.bodies["mech"].get("piston").unwrap().vel[1].powi(2);
    let py_before: f64 = rt_ke.points["gas"].vel.iter().map(|v| v[1]).sum::<f64>()
        + rt_ke.bodies["mech"].get("piston").unwrap().vel[1];

    rt_ke.step_tick(1.0).unwrap();

    let p_vel_y = rt_ke.bodies["mech"].get("piston").unwrap().vel[1];
    let ke_after = rt_ke.points["gas"].total_kinetic_energy() + 0.5 * 1.0 * p_vel_y * p_vel_y;
    let py_after: f64 = rt_ke.points["gas"].vel.iter().map(|v| v[1]).sum::<f64>() + p_vel_y;
    assert!(
        (py_after - py_before).abs() < 1e-9,
        "有限质量多命中总动量必须守恒: before={py_before}, after={py_after}"
    );
    assert!(
        (ke_after - ke_before).abs() / ke_before < 1e-9,
        "有限质量多命中总动能必须精确守恒（杜绝动能翻倍）: before={ke_before}, after={ke_after}"
    );

    // 3. N >= 256 原生 2D Metal GPU 变体：断言真实命中 DispatchBackend::Gpu、加热抬升活塞且冲量恒等式精确成立
    let mut rt_gpu_hot = compile_runtime(&make_piston(256, 5.5, false));
    let mut rt_gpu_cold = compile_runtime(&make_piston(256, 0.3, false));
    rt_gpu_hot.set_allow_gpu(true);
    rt_gpu_cold.set_allow_gpu(true);

    rt_gpu_hot.step_ticks(45, 1.0).unwrap();
    rt_gpu_cold.step_ticks(45, 1.0).unwrap();

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        assert!(
            rt_gpu_hot
                .dispatch_log
                .iter()
                .any(|e| e.backend == DispatchBackend::Gpu),
            "N=256 2D 活塞在 macOS 上必须真实命中原生 Metal GPU (DispatchBackend::Gpu)"
        );
        let y_gh = rt_gpu_hot.bodies["mech"].get("piston").unwrap().pos[1];
        let y_gc = rt_gpu_cold.bodies["mech"].get("piston").unwrap().pos[1];
        assert!(
            y_gh > y_gc + 0.1,
            "GPU 256 粒子加热活塞应高于冷却活塞: y_hot={y_gh:.4}, y_cold={y_gc:.4}"
        );
        let p_gpu = rt_gpu_hot.evaluate_measure("p_probe_a").unwrap();
        let jn_gpu = rt_gpu_hot.contact_ledgers["hit1"].total_impulse_in_window(
            rt_gpu_hot.epoch,
            Some("-y"),
            0.25,
            rt_gpu_hot.sim_time,
        );
        assert!(
            (p_gpu * 5.6 * 0.25 - jn_gpu).abs() < 1e-6,
            "GPU 同步围栏回读账本必须满足 P*A*W = sum(|J_n|): P*A*W={}, sum={}",
            p_gpu * 5.6 * 0.25,
            jn_gpu
        );
    }
}
