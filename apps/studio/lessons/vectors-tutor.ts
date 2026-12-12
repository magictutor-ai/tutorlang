/**
 */

export const VECTORS_TUTOR_ID = "vectors-tutor";
export const VECTORS_TUTOR_TITLE = "1.5 向量的表示、相加与数乘";

export const VECTORS_TUTOR_SOURCE = String.raw`# 1. 课题与第 1 节：路程 vs 位移，标量 vs 向量，符号 A⃗ 与 A（V2 D2 完整还原）
vec_topic = h1("1.5 向量的表示、相加与数乘", subtitle="怎样把大小与方向一起计算，描述位移和拉力？")
say("前面，我们练习了怎样记录测量结果，怎样计算和保留精度。现在试着用这些工具描述一次运动：只告诉别人你走了多少米，他就能找到你吗？")

h2("1. 路程与位移：向东 90 m 再向北 50 m")
text("标量：大小与单位；向量：还需方向")
tex(r"\span{vec}{\vec A}\text{：位移向量}\qquad\span{size}{A}\text{：位移大小}")

sc_s1 = scene()
s1 = sc_s1.view(
    "1. 路程与位移（可拖动终点）",
    bounds=[-25, 118, -48, 112],
    axes=True,
    axes_color="#94a3b8",
    x_label="东 / +x",
    y_label="北 / +y",
    unit="m",
    step=20,
    font_size=24,
)
step, ex, ny = s1.state('start', 90.0, 50.0)
show_east = step != "start"
show_north = step == "north" or step == "disp"
show_disp = step == "disp"
tx = ex if show_east else 0.0
ty = ny if show_north else 0.0

s1.segment((0, ny), (ex, ny), id="proj_y1", stroke="#94a3b8", width=1.4,
          dashed=True, opacity=0.85 if show_north else 0.0)
s1.segment((ex, 0), (ex, ny), id="proj_x1", stroke="#94a3b8", width=1.4,
          dashed=True, opacity=0.85 if show_north else 0.0)
s1.vector((0, 0), (ex, 0), id="v_east", stroke="blue-600", width=2.8,
         opacity=1.0 if show_east else 0.0)
s1.vector((ex, 0), (ex, ny), id="v_north", stroke="amber-600", width=2.8,
         opacity=1.0 if show_north else 0.0)
s1.vector((0, 0), (ex, ny), id="v_disp", stroke="violet-600", width=3.0,
         opacity=1.0 if show_disp else 0.0)
s1.point((tx, ty), id="trav1", radius=0.14, fill="violet-600", stroke="white",
        opacity=1.0 if show_east else 0.0) \
 .on_drag(vary(["ex", "ny"], min=10.0, max=110.0))
say(
    speech="先看这段移动。横轴向东为正，纵轴向北为正，交点记作零。每个刻度代表二十米。你先向东走九十米，再向北走五十米。",
    caption="先看这段移动：横轴向东为正，纵轴向北为正，交点记作 0，先向东走 90 m，再向北走 50 m。",
).at("向东走", [
    s1.to(step="east", duration=1000),
]).at("向北走", [
    s1.to(step="north", duration=1000),
])

say(
    speech="沿着走过的路线累计，路程是一百四十米。这个数告诉你走过多少路。但只听到这个数，别人能确定你现在的位置吗？",
    caption="沿着走过的路线累计，路程是 140 m。只听到这个数，别人能确定你现在的位置吗？",
)

say("要说清位置怎样改变，就得从出发点看向现在的终点。起点到终点的这支箭头，同时记录变化的大小和方向。这个带方向的位置变化，叫位移。").at("这支箭头", [
    s1.to(step="disp", duration=900),
])

say(
    speech="位移的大小是两点间的直线距离，方向从起点指向终点。它不是把走过的路拉直，也不是一百四十米的另一种写法。箭尾标起点，箭尖标终点。",
    caption="位移大小是两点间直线距离，方向从起点指向终点；箭尾标起点，箭尖标终点（不是路程 140 m）。",
)

say("长度、质量和速率只需大小与单位，这类量叫标量。位移还要带方向，是向量。图上箭头的长短表示大小，箭尖朝向表示方向。")

say(
    speech="除了在图上画箭头，写算式时，我们也需要一个符号来表示向量。比如，用字母 A 表示这次位移，要在字母上方加一个小箭头，读作向量 A。这个符号同时包含大小和方向。如果只写不带箭头的 A，这里表示位移的大小，不包含方向。",
    caption="写算式时，用带箭头的 A（A⃗）表示这次位移的向量（含大小与方向）；只写不带箭头的 A 仅表示位移大小。",
)

say("物理要描述位移和速度，还要分析几个力共同作用。它们都会遇到大小和方向的计算。学会向量，就有了一种进入物理世界的基本语言：用同一套规则描述变化、比较方向，求出共同的效果。")

# =============================================================================
# 2. 第 2 节：横竖分量 (90, 50) 与平移不变性
# =============================================================================
h2("2. 分量表示与平移不变性")
tex(r"\vec A = \begin{pmatrix}\span{cx}{90}\\\span{cy}{50}\end{pmatrix}\,\mathrm m")
tex(r"(x_{\text{尖}}-x_{\text{尾}},\;y_{\text{尖}}-y_{\text{尾}})=(90,50)\,\mathrm m")

sc_s2 = scene()
s2 = sc_s2.view(
    "2. 分量表示与平移不变性（可拖动紫色向量平移）",
    bounds=[-45, 130, -30, 88],
    axes=True,
    axes_color="#94a3b8",
    x_label="东 / +x",
    y_label="北 / +y",
    unit="m",
    step=20,
    font_size=24,
)
tx, ty, show_x, show_y = s2.state(0.0, 0.0, False, False)

s2.vector((0, 0), (90, 0), id="vx2", stroke="blue-600", width=2.8,
         label="90 m", opacity=1.0 if show_x else 0.0)
s2.vector((90, 0), (90, 50), id="vy2", stroke="amber-600", width=2.8,
         label="50 m", opacity=1.0 if show_y else 0.0)
s2.vector((tx, ty), (tx + 90, ty + 50), id="r_shift", stroke="violet-600", width=3.0,
         label="拖动平移") \
 .on_drag(vary(["tx", "ty"], min=-35.0, max=35.0))
s2.point((tx, ty), id="tail2", radius=0.18, fill="violet-600", stroke="white",
        label=f"箭尾 ({round(tx)}, {round(ty)})") \
 .on_drag(vary(["tx", "ty"], min=-35.0, max=35.0))
s2.point((tx + 90, ty + 50), id="tip2", radius=0.16, fill="violet-600", stroke="white",
        label=f"箭尖 ({round(tx + 90)}, {round(ty + 50)})") \
 .on_drag(vary(["tx", "ty"], min=-35.0, max=35.0))
say(
    speech="同一个终点，也可以用两个数描述。先沿横轴向东九十米，再平行纵轴向北五十米。把横向写在前，竖向写在后，这就是这支位移箭头的两个分量。",
    caption="同一个终点可用两个分量描述：先向东 90 m，再向北 50 m，记作 (90, 50) m。",
).at("向东九十米", [
    s2.to(show_x=True, duration=700),
]).at("向北五十米", [
    s2.to(show_y=True, duration=700),
])

say(
    speech="把整支箭头平移，箭尾和箭尖的位置都变了，但两端之间仍然向东九十米、向北五十米。分量记录的是这两个位置的差，不是永远照抄箭尖的坐标。",
    caption="把箭头平移后两端位置改变，但两端之差仍为向东 90 m、向北 50 m。",
).at("平移", [
    s2.to(tx=-25.0, ty=20.0, duration=1400),
])

say("你可以暂停拖动端点，检查箭头的长短、朝向和两个分量。移动的是表示位移的箭头，不是把实际的出发地点搬走。")

# 2.1 可折叠子追问
h3("为什么平移箭头不改变这个向量？", collapsible=True)

sc_qa_shift = scene()
qa_shift = sc_qa_shift.view(
    "平移不变性对比（可拖动紫色向量重合对比）",
    bounds=[-18, 108, -12, 80],
    axes=False,
)
shifted = qa_shift.state(True)
qa_shift.vector((0, 0), (90, 50), id="q_orig", stroke="slate-400", width=5, label="原向量")
ox, oy = (-5.0, 18.0) if shifted else (0.0, 0.0)
qa_shift.vector((ox, oy), (ox + 90, oy + 50), id="q_moved", stroke="violet-600", width=6, label="平移后") \
 .on_drag(between([{"shifted": shifted} | {"shifted": False}, {"shifted": shifted} | {"shifted": True}]))
say("因为向量只关心终点相对起点变化了多少，平移既没有拉长它，也没有转动它，所以仍是同一个向量。")

# =============================================================================
# 3. 第 3 节：比例尺作图
# =============================================================================
h2("3. 比例尺作图：箭头应该画多长？")
text("比例尺切换：1 cm = 20 m → 30 m（图长 4.5 cm → 3.0 cm）")

sc_s3 = scene()
s3 = sc_s3.view(
    "3. 比例尺作图（可拖动箭头尖端切换比例尺）",
    bounds=[-0.5, 6.5, -2.2, 2.6],
    axes=False,
)
scale = s3.state('20m')
cm_len = 4.5 if scale == "20m" else 3.0
s3.segment((0, 0.3), (6, 0.3), id="r_axis", stroke="slate-400", width=3)
for i in range(7):
    s3.segment((i, 0.3), (i, 0.1), id=f"r_tk_{i}", stroke="slate-400", width=2)
    s3.text(str(i), (i, -0.35), id=f"r_lbl_{i}", fill="slate-500", font_size=12)
s3.vector((0, 0.3), (cm_len, 0.3), id="v_scale", stroke="blue-600", width=6)
s3.point((cm_len, 0.3), id="scale_tip", radius=0.16, fill="blue-600", stroke="white",
        label=f"{cm_len} cm") \
 .on_drag(between([{"scale": scale} | {"scale": "20m"}, {"scale": scale} | {"scale": "30m"}]))
s3.text(f"图上长 {cm_len} cm（表示向东 90 m）", (3.0, 1.7), id="scale_read", fill="blue-600", font_size=15)
say(
    speech="刚才，我们用两个数记录了位移。现在，如果要把它画在纸上，箭头应该画多长？先取前面向东九十米这一段。",
    caption="如果要把向东 90 m 的位移画在纸上，箭头应该画多长？",
)
say(
    speech="先约定图上一厘米代表二十米。这就是比例尺。九十米里面有几个二十米，图上就画几厘米。九十除以二十，得到四点五，所以箭头画四点五厘米长。屏幕上的厘米刻度按比例显示，不是屏幕本身的实际厘米。",
    caption="按比例尺 1 cm = 20 m：90 ÷ 20 = 4.5 cm，图上画 4.5 cm。",
)
say(
    speech="如果想把这段位移画得短一些，可以改成图上一厘米代表三十米。先想一想：现在箭头应该画几厘米长？",
    caption="如果改成 1 cm = 30 m，现在箭头应该画几厘米长？",
)
say(
    speech="九十除以三十，得到三。箭头缩短到三厘米，表示的仍是向东九十米。改变的是画法，不是这次位移。所以，读箭头的长度时，也要看它使用的比例尺。",
    caption="90 ÷ 30 = 3 cm，箭头缩短到 3 cm，表示的仍是向东 90 m；读长度必须核对比例尺。",
).at("缩短到", [
    s3.to(scale="30m", duration=1500),
])

# =============================================================================
# 4. 第 4 节：相反方向与一维相加（+11 与 −3）
# =============================================================================
h2("4. 相反方向相加：+11 与 −3")
tex(r"11 + (\span{rev}{-3}) = +8")

sc_s4 = scene()
s4 = sc_s4.view(
    "4. 相反方向相加（可拖动橙色 −3 箭头平移到 +11 末端）",
    bounds=[-2.5, 13, -2.2, 3.2],
    axes=False,
)
stage = s4.state('init')
s4.segment((-2, 0), (12, 0), id="ax1d", stroke="slate-400", width=3)
for n in range(-2, 13, 2):
    s4.segment((n, -0.15), (n, 0.15), id=f"tk1d_{n}", stroke="slate-400", width=2)
    s4.text(str(n), (n, -0.48), id=f"lb1d_{n}", fill="slate-500", font_size=12)

s4.vector((0, 0.75), (11, 0.75), id="v_pos11", stroke="blue-600", width=6, label="+11")

neg_tail = (3.0, 1.7) if stage == "init" else (11.0, 1.65)
neg_tip = (0.0, 1.7) if stage == "init" else (8.0, 1.65)
s4.vector(neg_tail, neg_tip, id="v_neg3", stroke="amber-600", width=6, label="−3（拖动）") \
 .on_drag(between([
     {"stage": stage} | {"stage": "init"},
     {"stage": stage} | {"stage": "shifted"},
     {"stage": stage} | {"stage": "result"},
 ]))

s4.vector((0, -1.05), (8, -1.05), id="v_res8", stroke="violet-600", width=6,
         label="+8", opacity=1.0 if stage == "result" else 0.0)
say(
    speech="在一条数轴上，第一支箭头向右十一单位，第二支向左三单位。约定向右为正，两个有符号分量就是正十一和负三。负号表示方向，向左箭头的大小仍是三。",
    caption="同轴相反方向：向右 11 记作 +11，向左 3 记作 −3（负号只表示方向，大小仍为 3）。",
)
say("相加时，把第二支箭头平移到第一支的末端。移动的是位置，长度和朝向保持不变。最后的合向量，从最初起点指向最后终点。").at("平移到", [
    s4.to(stage="shifted", duration=1400),
]).at("合向量", [
    s4.to(stage="result", duration=700),
])
say(
    speech="沿数轴看，是先前进十一，再退回三，终点落在正八。这里向量相加可以用有符号数加法表达。",
    caption="沿数轴看：11 + (−3) = +8，合向量从起点指向 +8。",
)

# =============================================================================
# 5. 第 5 节：小车拉力与首尾相接合力
# =============================================================================
h2("5. 首尾相接与小车合力")
text("同向等大拉力叠加：合力长度为单力的 2 倍")

sc_s5 = scene()
s5 = sc_s5.view(
    "5. 首尾相接与小车合力（抓住橙色「乙」箭头往右拖到甲箭尖）",
    bounds=[-1.8, 5.2, -1.6, 3.6],
    axes=False,
)
mode = s5.state('origin')
s5.rect((-1.15, -0.32), 1.1, 0.65, id="cart_box", fill="slate-200", stroke="slate-500", label="小车")
s5.circle((-0.94, -0.45), 0.14, id="w1", stroke="slate-500", fill="slate-400")
s5.circle((-0.26, -0.45), 0.14, id="w2", stroke="slate-500", fill="slate-400")
s5.circle((-0.94, 0.45), 0.14, id="w3", stroke="slate-500", fill="slate-400")
s5.circle((-0.26, 0.45), 0.14, id="w4", stroke="slate-500", fill="slate-400")

s5.vector((0, 0), (2.0, 0), id="fA", stroke="blue-600", width=6, label="甲")
fb_a = (0.0, 0.0) if mode == "origin" else (2.0, 0.0)
fb_b = (0.0, 2.0) if mode == "origin" else ((2.0, 2.0) if mode == "tip_to_tail" else (4.0, 0.0))
s5.vector(fb_a, fb_b, id="fB", stroke="amber-600", width=6, label="乙（拖动）") \
 .on_drag(between([
     {"mode": mode} | {"mode": "origin"},
     {"mode": mode} | {"mode": "tip_to_tail"},
     {"mode": mode} | {"mode": "parallel"},
 ]))

res_tip = (2.0, 2.0) if mode != "parallel" else (4.0, 0.0)
s5.vector((0, 0), res_tip, id="f_res", stroke="violet-600", width=6,
         label="合力", opacity=0.0 if mode == "origin" else 1.0)
say("向量加法也能计算拉力。甲向右拉小车，乙向上拉，两股拉力同时作用。力也可以按箭头的规则相加：在图上平移乙的箭头，把箭尾接到甲的箭尖，大小和方向保持不变。").at("平移", [
    s5.expect(mode="tip_to_tail", prompt="抓住橙色「乙」箭头拖到蓝色「甲」箭尖完成首尾相接"),
])
say("从共同起点连到最后的箭尖，得到朝右上方的斜箭头。它表示这两股拉力的共同作用，叫作合力。这里的箭头表示力，不能把它当作小车已经走过的路线。")
say("如果乙也改成向右拉，两股同向、等大的拉力，就能用一支长度加倍的箭头表示。向量相加和把向量乘二，在这里联系起来了。").at("改成向右拉", [
    s5.to(mode="parallel", duration=1300),
])

# =============================================================================
# 6. 第 6 节：先东后北 = 先北后东，分量分别相加
# =============================================================================
h2("6. 分量重组：先东后北 = 先北后东")
tex(r"\begin{pmatrix}90\\0\end{pmatrix}+\begin{pmatrix}0\\50\end{pmatrix}=\begin{pmatrix}\span{sumx}{90}\\\span{sumy}{50}\end{pmatrix}\,\mathrm m")

sc_s6 = scene()
s6 = sc_s6.view(
    "6. 分量重组与矩阵加法（拖动蓝/橙箭头交换顺序）",
    bounds=[-30, 125, -25, 85],
    axes=True,
    axes_color="#94a3b8",
    x_label="东 / +x",
    y_label="北 / +y",
    unit="m",
    step=20,
    font_size=24,
)
order, show_r = s6.state('en', False)
is_ne = order == "ne"
s6.segment((0, 0), (90, 0), id="ref_e", stroke="slate-300", width=3)
s6.segment((90, 0), (90, 50), id="ref_n", stroke="slate-300", width=3)
s6.point((0, 0), id="gO", radius=0.14, fill="slate-500")
s6.point((90, 50), id="gEnd", radius=0.16, fill="slate-600", label="终点")

ea, eb = ((0, 50), (90, 50)) if is_ne else ((0, 0), (90, 0))
na, nb = ((0, 0), (0, 50)) if is_ne else ((90, 0), (90, 50))
s6.vector(ea, eb, id="vg_x", stroke="blue-600", width=6, label="90 m") \
 .on_drag(between([{"order": order, "show_r": show_r} | {"order": "en"}, {"order": order, "show_r": show_r} | {"order": "ne"}]))
s6.vector(na, nb, id="vg_y", stroke="amber-600", width=6, label="50 m") \
 .on_drag(between([{"order": order, "show_r": show_r} | {"order": "en"}, {"order": order, "show_r": show_r} | {"order": "ne"}]))
s6.vector((0, 0), (90, 50), id="vg_r", stroke="violet-600", width=6,
         label="合位移", opacity=1.0 if show_r else 0.0)
say("这两步移动还能换个顺序。先向东再向北，和先向北再向东，终点会不会改变？保持每段的长度和方向，只换先后。").at("只换先后", [
    s6.to(order="ne", duration=1400),
])
say(
    speech="两段箭头平移以后，仍然连接同一个终点。向东的九十米，只计入横向；向北的五十米，只计入竖向。横向合计九十加零，竖向合计零加五十。",
    caption="交换顺序后仍达同一终点：横向 90 + 0 = 90 m，竖向 0 + 50 = 50 m。",
).at("同一个终点", [
    s6.to(show_r=True, duration=600),
])
say("以后两支斜箭头相加，也可以先拆成横竖移动，再把同方向的移动放在一起。计算式里的横分量相加、竖分量相加，就是这件事的数字写法。")

# =============================================================================
# 7. 第 7 节：向量数乘（×2、×1/3、×(-1.8)、×0 零向量）
# =============================================================================
h2("7. 向量数乘：缩放、反向与零向量")
tex(r"c\begin{pmatrix}90\\50\end{pmatrix}=\begin{pmatrix}\span{sx}{90c}\\\span{sy}{50c}\end{pmatrix}\,\mathrm m")
text("零向量：大小为 0，无确定方向")

sc_s7 = scene()
s7 = sc_s7.view(
    "7. 向量数乘与零向量（拖动紫色箭尖连续缩放）",
    bounds=[-210, 210, -130, 130],
    axes=True,
    axes_color="#94a3b8",
    x_label="东 / +x",
    y_label="北 / +y",
    unit="m",
    step=50,
    font_size=24,
)
c = s7.state(1.0)
sx, sy = 90.0 * c, 50.0 * c
s7.vector((0, 0), (90, 50), id="sOrig", stroke="slate-300", width=6, label="原向量")
s7.vector((0, 0), (sx, sy), id="v_scaled", stroke="violet-600", width=6)
s7.point((sx, sy), id="sScaledTip", radius=0.2, fill="violet-600", stroke="white",
        label=f"c={round(c, 2)} ({round(sx, 1)}, {round(sy, 1)})") \
 .on_drag(vary("c", min=-2.0, max=2.5))
say("加法是把移动接起来。乘一个数，则是一起缩放这次移动。淡色箭头保留原来的大小和方向，把彩色箭头乘二，会怎样？")
say(
    speech="方向不变，长度变成两倍。横向从九十变成一百八十米，竖向从五十变成一百米。两个分量都乘二，不能只改其中一个。",
    caption="乘 2：方向不变、长度翻倍，分量变为 (180, 100) m。",
).at("变成两倍", [
    s7.to(c=2.0, duration=1200),
])
say(
    speech="乘三分之一，方向仍相同，长度缩成三分之一。横向三十米、竖向约十六点七米。数乘是让整个向量按同一个倍数变化。",
    caption="乘 1/3：方向不变、长度缩成 1/3，分量约为 (30, 16.7) m。",
).at("三分之一", [
    s7.to(c=0.333, duration=1100),
])
say(
    speech="先恢复原长，再乘负一点八。负号让方向相反，一点八决定长度倍数。两个分量都变成负数，所以箭头同时向西、向南。负的是分量，不是几何长度。",
    caption="乘 −1.8：负号使方向相反、长度放大 1.8 倍，分量为负，箭头指向西南。",
).at("负一点八", [
    s7.to(c=-1.8, duration=1300),
])
say("乘零时两个分量都为零，箭头缩到起点。这叫零向量，没有确定方向。").at("乘零时", [
    s7.to(c=0.0, duration=1000),
])

# =============================================================================
# 8. 第 8 节：尺子与量角器测量读数（约 103 m，东偏北 29°）
# =============================================================================
h2("8. 测量读数：约 103 m，东偏北 29°")
text("图解结果：约 103 m，东偏北 29°")

sc_s8 = scene()
s8 = sc_s8.view(
    "8. 尺规与量角器读数",
    bounds=[-30, 125, -30, 85],
    axes=True,
    axes_color="#94a3b8",
    x_label="东 / +x",
    y_label="北 / +y",
    unit="m",
    step=20,
    font_size=24,
)
tool = s8.state('raw')
show_ruler = tool == "ruler"
show_prot = tool == "protractor" or tool == "angle"
show_ang = tool == "angle"

s8.segment((0, 0), (90, 0), id="m_ref_x", stroke="slate-300", width=3)
s8.segment((90, 0), (90, 50), id="m_ref_y", stroke="slate-300", width=3)
s8.vector((0, 0), (90, 50), id="mr", stroke="violet-600", width=6)

m_ang_rad = atan(50.0 / 90.0)
m_cos = cos(m_ang_rad)
m_sin = sin(m_ang_rad)

# 毫米刻度尺（可拖动在 无工具 ↔ 尺子 ↔ 量角器 ↔ 读出角度 间切换）
r_op = 1.0 if show_ruler else 0.0
s8.segment(
    (3 * m_sin, -3 * m_cos),
    (120 * m_cos + 3 * m_sin, 120 * m_sin - 3 * m_cos),
    id="r_base",
    stroke="slate-500",
    width=3,
    opacity=r_op,
).on_drag(between([
    {"tool": tool} | {"tool": "raw"},
    {"tool": tool} | {"tool": "ruler"},
    {"tool": tool} | {"tool": "protractor"},
    {"tool": tool} | {"tool": "angle"},
]))
for k in range(0, 61, 5):
    dist_m = k * 2
    off_d = -3 if k > 0 else 0
    off_u = -8 if k % 10 == 0 else -5.5
    s8.segment(
        (dist_m * m_cos - off_d * m_sin, dist_m * m_sin + off_d * m_cos),
        (dist_m * m_cos - off_u * m_sin, dist_m * m_sin + off_u * m_cos),
        id=f"rtk_{k}",
        stroke="slate-500",
        width=2,
        opacity=r_op,
    )
for mm_step in [51, 52, 53, 54, 56, 57, 58, 59]:
    dist_mm = mm_step * 2
    s8.segment(
        (dist_mm * m_cos + 3 * m_sin, dist_mm * m_sin - 3 * m_cos),
        (dist_mm * m_cos + 4.8 * m_sin, dist_mm * m_sin - 4.8 * m_cos),
        id=f"rmm_{mm_step}",
        stroke="slate-400",
        width=1.5,
        opacity=r_op,
    )
for cm in range(7):
    dm = cm * 20
    s8.text(str(cm), (dm * m_cos + 10 * m_sin, dm * m_sin - 10 * m_cos),
           id=f"rcm_{cm}", fill="slate-600", font_size=12, opacity=r_op)
s8.text("cm", (123 * m_cos + 10 * m_sin, 123 * m_sin - 10 * m_cos),
       id="rcm_u", fill="slate-600", font_size=12, opacity=r_op)

# 量角器弧与细刻度
p_op = 1.0 if show_prot else 0.0
s8.arc((0, 0), 43, 0, pi / 2, id="m_arc", stroke="slate-400", stroke_width=2, opacity=p_op)
for deg_step in range(0, 91, 10):
    arad = deg_step * pi / 180.0
    s8.segment(
        (43 * cos(arad), 43 * sin(arad)),
        (46.5 * cos(arad), 46.5 * sin(arad)),
        id=f"ptk_{deg_step}",
        stroke="slate-500",
        width=2,
        opacity=p_op,
    )
for deg_fine in range(20, 41, 1):
    arad_f = deg_fine * pi / 180.0
    s8.segment(
        (43 * cos(arad_f), 43 * sin(arad_f)),
        (45.0 * cos(arad_f), 45.0 * sin(arad_f)),
        id=f"pfine_{deg_fine}",
        stroke="slate-400",
        width=1.3,
        opacity=p_op,
    )
for deg_lbl in [0, 20, 30, 40, 60, 90]:
    lbl_deg_pos = 18.5 if deg_lbl == 20 else (33.5 if deg_lbl == 30 else (41.5 if deg_lbl == 40 else deg_lbl))
    lbl_rad = 55.5 if (deg_lbl == 20 or deg_lbl == 30 or deg_lbl == 40) else 53
    arad_l = lbl_deg_pos * pi / 180.0
    s8.text(str(deg_lbl) + "°", (lbl_rad * cos(arad_l), lbl_rad * sin(arad_l)),
           id=f"plbl_{deg_lbl}", fill="slate-600", font_size=11, opacity=p_op)

# 29° 读数扇形与标注
a_op = 1.0 if show_ang else 0.0
s8.arc((0, 0), 22, 0, m_ang_rad, sector=True, id="m_ang",
      fill="emerald-400", stroke="green-600", opacity=0.45 * a_op)
s8.text("29°", (28, 8), id="ang_lbl", fill="green-600", font_size=15, opacity=a_op)
say(
    speech="前面，我们画出了两段位移的合箭头。现在用尺子和量角器，读出它的大小和方向。仍按图上一厘米表示二十米作图。",
    caption="用尺子和量角器读出合箭头的大小与方向（比例尺 1 cm = 20 m）。",
)
say("先放好尺子。把零刻度移到箭尾，再让尺边沿着箭头的方向。注意，要从零刻度读到箭尖，不能从尺子的外边缘开始。").at("先放好尺子", [
    s8.to(tool="ruler", duration=500),
])
say(
    speech="先看整厘米，箭尖超过了五厘米。再放大尺子末端，每小格是零点一厘米。箭尖在五点一和五点二之间，接近中间。你会把图长估读成多少厘米？",
    caption="每小格 0.1 cm，箭尖在 5.1 cm 与 5.2 cm 中间附近，你会估读成多少 cm？",
)
say(
    speech="可以估读为五点一五厘米左右。最后这个五是估计出来的，不是刻度直接标出的。每厘米代表二十米，乘起来，位移大小约一百零三米。",
    caption="估读约 5.15 cm（最后一位 5 为估读）；5.15 × 20 m ≈ 103 m。",
)
say("大小已经读出，再量方向。把量角器中心移到箭尾，零度线对齐向东。这样，我们读的是从向东转向箭头的角度。").at("量角器", [
    s8.to(tool="protractor", duration=500),
])
say(
    speech="先找到二十度和三十度，再看这一区间每格一度的细刻度。斜箭头比三十度少大约一度，因此读作约二十九度。从向东朝北转，所以方向叫东偏北二十九度。",
    caption="斜箭头比 30° 少约 1°，读作约 29°；方向为东偏北 29°。",
).at("二十九度", [
    s8.to(tool="angle", duration=600),
])
say(
    speech="把大小和方向合在一起，图解结果是约一百零三米，东偏北二十九度。图解受作图和读数精度限制，后面学习计算方法时，再用计算核对。",
    caption="图解合位移：大小约 103 m，方向东偏北 29°。",
)
say("首尾相接告诉我们怎样找到总效果。下一步反过来：一支斜箭头，能不能用水平和竖直两个方向表达？这个问题会把图解和计算连接起来。")`;
