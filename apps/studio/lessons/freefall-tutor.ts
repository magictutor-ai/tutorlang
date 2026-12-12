export const FREEFALL_TUTOR_ID = "freefall-tutor";
export const FREEFALL_TUTOR_TITLE = "自由落体：铁球与羽毛的三列对照";

export const FREEFALL_TUTOR_SOURCE = `# 1. 课题引言与高度标尺函数
ff = h1("自由落体：铁球与羽毛的三列对照", subtitle="1 kg 铁球和 1 g 羽毛同时松手，谁先落地？")
say("1 千克铁球和 1 克羽毛同时松手，真的总是铁球先落地吗？我们把它们放进三种不同气压的实验室对比。")

def draw_rulers(v):
    for h in [-3, 0, 3]:
        v.box((-3.1, h), width=1.1, height=0.5, label=f"h={h+3}", color="slate-400")

# 2. 三列气压对照实验（单 scene 三视口并排）
s_lab = h2("1. 常压、稀薄空气与真空对照实验")
lab = scene(cols=3)
air = lab.view("A. 常压空气实验室", bounds=[-4, 4, -5, 5], axes=False)
thin = lab.view("B. 稀薄空气实验室", bounds=[-4, 4, -5, 5], axes=False)
vac = lab.view("C. 真空实验室", bounds=[-4, 4, -5, 5], axes=False)

draw_rulers(air)
draw_rulers(thin)
draw_rulers(vac)

iron_air = air.box((-1.1, 3.2), width=1.1, height=0.8, label="铁球 1kg", color="slate-600")
feather_air = air.box((1.2, 3.2), width=1.1, height=0.8, label="羽毛 1g", color="amber-500")
say("常压下空气阻力几乎不拖慢铁球，但严重托住羽毛，铁球遥遥领先。").at_keyword("start", [
    camera_focus(air),
    iron_air.tween(y=-3.2, duration=900, easing="inQuad"),
    feather_air.tween(y=-3.2, duration=2800, easing="outQuad"),
])

iron_thin = thin.box((-1.1, 3.2), width=1.1, height=0.8, label="铁球 1kg", color="slate-600")
feather_thin = thin.box((1.2, 3.2), width=1.1, height=0.8, label="羽毛 1g", color="amber-500")
say("抽走九成空气后，再对比中间这列：羽毛明显加快，与铁球差距迅速缩小。").at_keyword("start", [
    camera_focus(thin),
    iron_thin.tween(y=-3.2, duration=900, easing="inQuad"),
    feather_thin.tween(y=-3.2, duration=1350, easing="inQuad"),
])

iron_vac = vac.box((-1.1, 3.2), width=1.1, height=0.8, label="铁球 1kg", color="slate-600")
feather_vac = vac.box((1.2, 3.2), width=1.1, height=0.8, label="羽毛 1g", color="amber-500")
eq_g = vac.tex(r"\\span{accel}{g = \\frac{mg}{m}} \\implies \\text{与质量无关}", (0, -4.1), visible=False)
say("完全抽成真空后，把三列拉到同一画面看：没有阻力干扰时，铁球与羽毛以完全相同的加速度同时落地。").at_keyword("start", [
    iron_vac.tween(y=-3.2, duration=900, easing="inQuad"),
    feather_vac.tween(y=-3.2, duration=900, easing="inQuad"),
]).at_keyword("三列拉到同一画面", [
    camera_fit(air, thin, vac),
]).at_keyword("加速度", [
    eq_g.write(),
])`;
