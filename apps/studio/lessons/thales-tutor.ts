/**
 */

export const THALES_TUTOR_ID = "thales-tutor";
export const THALES_TUTOR_TITLE = "泰勒斯定理：圆周上的直角";

export const THALES_TUTOR_SOURCE = `# 1. 课题引言与直径圆周角问题
thales = h1("泰勒斯定理：圆周上的直角", subtitle="半圆所对的圆周角 ∠ACB 为何恒等于 90°？")
say("在半圆上任取一点 C 并连接直径两端，∠ACB 为什么总是直角？我们通过拖动观察与辅助线来揭开原因。")

# 2. 第 1 节：拖动点 C 实证直角不变性
s1 = h2("1. 拖动实证：直角不变性")
sc1 = scene()
v1 = sc1.view("1. 拖动实证", bounds=[-5, 5, -4, 4], axes=False)
c = v1.circle((0, 0), 3)
A = v1.point(-3, 0, fixed=True)
B = v1.point(3, 0, fixed=True)
C = v1.point(c)
AB = v1.segment(A, B)
AC = v1.segment(A, C)
BC = v1.segment(B, C)
ang = v1.angle(A, C, B)
say("先别急着证明，试着拖动点 C，看看角 ACB 的度数会不会变？").at_keyword("start", [
    indicate(C, ang),
])

# 3. 第 2 节：连接半径辅助线（draft=True 临时参考线离焦自动淡出）
s2 = h2("2. 辅助线：拆出两个等腰三角形")
sc2 = scene()
v2 = sc2.view("2. 构造等腰三角形", bounds=[-5, 5, -4, 4], axes=False)
aux = v2.circle((0, 0), 3, draft=True)
O = v2.point(0, 0)
OC = v2.segment(O, C, color="amber-700", width=4, visible=False)
ang_label = v2.text("∠C = α + β", (1.2, 2.9))
say("我们从圆心 O 连一条半径到 C。因为三条半径相等，瞬间拆出两个等腰三角形。").at_keyword("连一条半径到 C", [
    OC.write(),
]).at_keyword("两个等腰三角形", [
    ang_label.circumscribe(1800),
])

qa1 = h3("为什么三条半径一定相等？", collapsible=True)
say("因为 A、B、C 三个点都在同一个圆周上，它们到圆心 O 的距离都是这个圆的半径 r。").at_keyword("start", [
    indicate(O, A, B, C),
]).at_keyword("end", [
    camera_focus(v2),
])

# 4. 第 3 节：公式推导与跨板连线
s3 = h2("3. 内角和消元得出 90°")
eq = tex(r"\\span{sum}{2(\\alpha + \\beta)} = 180^\\circ \\implies \\alpha + \\beta = 90^\\circ")
say("还记得上一步拆分出来的 α 和 β 吗？把内角和加起来，立刻消元得到 90°。").at_keyword("上一步", [
    camera_fit(v2, s3),
    connect(eq.span("sum"), v2.ang_label, label="代入", duration=4000),
])`;
