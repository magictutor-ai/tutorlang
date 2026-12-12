/**
 */

export const PYTHAGOREAN_TUTOR_ID = "pythagorean-tutor";
export const PYTHAGOREAN_TUTOR_TITLE = "勾股定理：a² + b² = c²";

export const PYTHAGOREAN_TUTOR_SOURCE = `# 1. 课题引言与直角三角形三边关系
pyth = h1("勾股定理：直角边平方和与面积证明", subtitle="为什么直角三角形两直角边平方和等于斜边平方？")
say("直角三角形的三条边之间有什么面积联系？让我们在三边外作正方形一探究竟。")

# 2. 第 1 节：构造直角三角形 OAB
s1 = h2("1. 构造直角三角形 OAB")
sc1 = scene()
v1 = sc1.view("1. 直角三角形 OAB", bounds=[-1.5, 7.5, -1.5, 6.5], axes=True)
O = v1.point(0, 0, fixed=True)
A = v1.point(3, 0, color="sky-400")
B = v1.point(0, 4, color="emerald-400")
tri = v1.polygon(O, A, B, color="sky-500")
right_ang = v1.angle(A, O, B, color="amber-400")
hyp = v1.vector(A, B, color="emerald-400", visible=False)
side_note = v1.text("a = {A_x:.1f}, b = {B_y:.1f}", (4.2, 4.6), color="sky-300")
say("构造直角三角形 OAB，两条直角边分别为 a 和 b，连接斜边向量 AB。").at_keyword("斜边", [
    hyp.write(),
]).at_keyword("直角边", [
    A.tween(x=4.5, duration=1200),
])

# 3. 第 2 节：三边平方与面积数据表
s2 = h2("2. 三边向外作正方形")
sc2 = scene()
v2 = sc2.view("2. 三边平方对比", bounds=[-3, 7, -3, 7], axes=False)
P_O = v2.point(0, 0, fixed=True)
P_A = v2.point(3, 0, fixed=True)
P_B = v2.point(0, 4, fixed=True)
tri2 = v2.polygon(P_O, P_A, P_B, color="sky-500")
tbl = v2.table(["边长", "平方值"], [["a = 3", "9"], ["b = 4", "16"], ["c = 5", "25"]], (3.2, 4.2), color="amber-400")
sq_note = v2.text("9 + 16 = 25", (3.2, 1.2), color="emerald-500")
say("分别计算两条直角边与斜边的平方，右侧数据表清晰展示出 9 加 16 恰好等于 25。").at_keyword("start", [
    tbl.indicate(),
]).at_keyword("25", [
    sq_note.circumscribe(1500),
])

# 4. 第 3 节：公式总结与预测问答
s3 = h2("3. 勾股恒等式结论")
eq = tex(r"\\span{legs}{a^2 + b^2} = \\span{hyp}{c^2}")
say("把面积对应关系写进代数式，就是著名的勾股定理 a² + b² = c²。").at_keyword("勾股定理", [
    camera_fit(v2, s3),
    connect(v2.sq_note, eq.span("legs"), label="面积对应", duration=3000),
])
predict_input(prompt="若两直角边分别为 6 和 8，斜边 c 等于多少？", answer="10")`;
