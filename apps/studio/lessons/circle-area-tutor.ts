/**
 */

export const CIRCLE_AREA_TUTOR_ID = "circle-area-tutor";
export const CIRCLE_AREA_TUTOR_TITLE = "圆的面积：割圆术与 πr²";

export const CIRCLE_AREA_TUTOR_SOURCE = `# 1. 课题引言与圆面积问题
ca = h1("圆的面积：割圆术与 πr²", subtitle="为什么圆的面积等于 πr²？")
say("圆的边界是弯曲的，怎样精确求它的面积？我们从半径出发，用多边形一步步化曲为直。")

# 2. 第 1 节：半径与圆周扫掠
s1 = h2("1. 半径与圆周扫掠")
sc1 = scene()
v1 = sc1.view("1. 半径决定圆面积", bounds=[-4.5, 4.5, -4.5, 4.5], axes=True)
O = v1.point(0, 0, fixed=True)
R = v1.point(2.5, 0, color="amber-500")
circ = v1.circle(O, R, color="sky-400")
rad_vec = v1.vector(O, R, color="amber-500")
r_readout = v1.text("r = {R_x:.2f}", (0.8, -0.7), color="amber-300")
eq1 = v1.tex(r"S = \\pi r^2", (0, -3.5), visible=False)
say("以原点 O 为圆心、r 为半径作圆；拖动点 R 感受半径如何决定整个圆面的大小。").at_keyword("start", [
    rad_vec.indicate(),
]).at_keyword("圆", [
    eq1.write(),
])

# 3. 第 2 节：扇形切分与内接六边形逼近
s2 = h2("2. 内接正多边形逼近")
sc2 = scene()
v2 = sc2.view("2. 内接六边形逼近", bounds=[-4.5, 4.5, -4.5, 4.5], axes=False)
O2 = v2.point(0, 0, fixed=True)
C2 = v2.circle(O2, 3, color="sky-500", draft=True)
P0 = v2.point(3, 0)
P1 = v2.point(1.5, 2.598)
P2 = v2.point(-1.5, 2.598)
P3 = v2.point(-3, 0)
P4 = v2.point(-1.5, -2.598)
P5 = v2.point(1.5, -2.598)
sec = v2.arc(O2, P0, P1, sector=True, color="emerald-400")
hex_poly = v2.polygon(P0, P1, P2, P3, P4, P5, color="violet-400", visible=False)
note_n = v2.text("n = 6 → ∞ 逼近圆面", (0, -3.7), color="violet-500")
say("当内接正多边形的边数不断倍增时，每一个微小扇形的弧边逐渐拉直。").at_keyword("内接正多边形", [
    hex_poly.write(),
]).at_keyword("倍增", [
    note_n.circumscribe(1500),
])

# 4. 第 3 节：极限推导与跨板连线
s3 = h2("3. 化曲为直：S = πr × r")
sc3 = scene()
v3 = sc3.view("3. 极限面积推导画板", bounds=[-6, 6, -4, 4], axes=False)
fb = v3.tex(
    r"C_{\\text{半}} = \\pi r \\\\ h = r \\\\ \\span{area}{S = \\pi r \\cdot r = \\pi r^2}",
    (0, 0.2),
)
say("把所有小扇形拼成近似长方形，底边长是半圆周长 πr，高是半径 r，立即得出 S = πr²。").at_keyword("半圆周长", [
    camera_fit(v2, v3),
    connect(fb.span("area"), v2.note_n, label="极限重合", duration=3200),
]).at_keyword("end", [
    camera_focus(v3),
])`;
