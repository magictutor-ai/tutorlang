/**
 */

export const SINE_WAVE_TUTOR_ID = "sine-wave-tutor";
export const SINE_WAVE_TUTOR_TITLE = "正弦函数与单位圆旋转矢量";

export const SINE_WAVE_TUTOR_SOURCE = `# 1. 课题引言与投影问题
sw = h1("正弦函数：从相量圆到周期波", subtitle="旋转矢量如何投影出正弦波 y = A·sin(ωx)？")
say("看似波动的 y = A·sin(ωx) 曲线，其实来自圆周上的匀速转动。一起看看这个投影过程。")

# 2. 第 1 节：旋转矢量相量圆
s1 = h2("1. 旋转矢量相量圆")
sc1 = scene()
v1 = sc1.view("1. 相量圆", bounds=[-3.5, 3.5, -3.5, 3.5], axes=True)
O = v1.point(0, 0, fixed=True)
Xref = v1.point(2.2, 0, fixed=True)
unit_c = v1.circle(O, 2.2, color="sky-500")
P = v1.point(unit_c, angle=0.8, color="amber-400")
phasor = v1.vector(O, P, color="amber-500")
tr_P = v1.trace(P, color="sky-400")
theta = v1.angle(Xref, O, P, color="emerald-400")
proj_label = v1.text("y = {P_y:.2f}", (-2.8, 2.6), color="amber-300")
say("在左侧相量圆上拖动旋转点 P，同时观察它留下的圆周轨迹与纵坐标高度变化。").at_keyword("旋转点 P", [
    P.tween(x=-1.55, y=1.55, duration=1500),
])

# 3. 第 2 节：正弦函数展开与跨板投影连线
s2 = h2("2. 正弦函数展开与周期")
sc2 = scene()
v2 = sc2.view("2. 正弦函数展开", bounds=[-4, 7, -3.2, 3.2], axes=True)
wave = v2.function("1.8*sin(x)", color="sky-400")
env_band = v2.inequality("y <= 1.8", color="sky-500", visible=False)
M = v2.point(v1.P, color="amber-400")
eq_wave = v2.tex(r"\\span{proj}{y} = A\\sin(\\omega x),\\quad T = \\frac{2\\pi}{\\omega}", (1.5, 2.5))
say("右侧把旋转高度展开成时间轴上的正弦曲线；注意点 M 的纵坐标时刻与左侧相量 P 同步。").at_keyword("展开", [
    env_band.write(),
]).at_keyword("同步", [
    camera_fit(v1, v2),
    connect(v1.P, eq_wave.span("proj"), label="高度投影", duration=3400),
]).at_keyword("end", [
    camera_focus(v2),
])`;
