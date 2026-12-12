/**
 */

export const CUBE_SECTION_TUTOR_ID = "cube-section-tutor";
export const CUBE_SECTION_TUTOR_TITLE = "正方体截面与内切球 (3D)";

export const CUBE_SECTION_TUTOR_SOURCE = `# 1. 课题引言与立体截面问题
cs = h1("正方体截面与内切球 (3D)", subtitle="棱长为 2 的正方体中有哪些对称截面与内切球性质？")
say("切开一个正方体，截面能出现什么图形？它的内切球又有多大？我们分两张图来观察。")

# 2. 第 1 节：空间正方体与正三角形截面
s1 = h2("1. 空间正方体与相邻顶点正三角形截面")
sc1 = scene()
v1 = sc1.view("1. 正三角形截面", mode="3d", axes=True)
A = v1.point_3d(-1, -1, -1, color="sky-400")
B = v1.point_3d(1, -1, -1, color="amber-400")
C = v1.point_3d(-1, 1, -1, color="amber-400")
D = v1.point_3d(-1, -1, 1, color="amber-400")
box3 = v1.cube_3d((0, 0, 0), 2, color="sky-500", alpha=0.18)
segBC = v1.segment_3d(B, C, color="emerald-400")
segBD = v1.segment_3d(B, D, color="emerald-400")
segCD = v1.segment_3d(C, D, color="emerald-400")
sec_plane = v1.plane_3d(B, C, D, color="amber-400", alpha=0.28, visible=False)
eq_tri = v1.tex(r"\\span{tri}{\\triangle BCD}\\text{ 为边长 }2\\sqrt{2}\\text{ 的正三角形}", (0, 3.3))
say("观察棱长为 2 的正方体，与原点相邻的三个顶点 B、C、D 之间分别连出三条面对角线。").at_keyword("start", [
    indicate(segBC, segBD, segCD),
]).at_keyword("面对角线", [
    sec_plane.write(),
])

# 3. 第 2 节：正方体内切球与体积对比
s2 = h2("2. 正方体内切球与体积对比")
sc2 = scene()
v2 = sc2.view("2. 内切球对比", mode="3d", axes=True)
O_in = v2.point_3d(0, 0, 0, fixed=True)
outer = v2.cube_3d(O_in, 2, color="sky-500", alpha=0.14)
inner_sphere = v2.sphere_3d(O_in, 1, color="rose-400", alpha=0.55, visible=False)
vol_eq = v2.tex(r"\\span{vol}{V_{\\text{球}} = \\frac{4}{3}\\pi r^3},\\quad S_{\\text{球}} = 4\\pi r^2", (0, 3.3))
say("往正方体内部放入恰好与六个面相切的内切球，半径 r = 1，体积恰好是正方体体积的一半多。").at_keyword("内切球", [
    inner_sphere.write(),
    camera_fit(v1, v2),
    connect(v1.eq_tri.span("tri"), vol_eq.span("vol"), label="空间不变量", duration=3200),
])`;
