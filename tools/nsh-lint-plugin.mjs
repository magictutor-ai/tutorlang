/**
 * TutorLang NSH 自定义 oxlint 插件（兼容 ESLint JS Plugin API）。
 *
 * 约束 NSH 响应式渲染、信号批处理、动画循环与异常处理最佳实践：
 * - 列表与条件：禁止 JSX 中直接 .map()（改用 <Each>）、禁止重复挂载 <Each>、禁止列表 cell 内创建 state、提示三元表达式重建
 * - 信号与副作用：禁止解构组件 props、禁止同引用 signal.set()、禁止事件回调中未批处理的多次 signal.set()、禁止 effect 无守卫写信号
 * - 动画与健壮性：禁止手写 requestAnimationFrame 驱动 UI（改用 Animated / AnimatedValue）、禁止空 catch 静默吞异常
 */

function unwrapExpression(node) {
  let current = node;
  while (
    current &&
    (current.type === "TSAsExpression" ||
      current.type === "TSTypeAssertion" ||
      current.type === "TSNonNullExpression" ||
      current.type === "ChainExpression")
  ) {
    current = current.expression;
  }
  return current;
}

function extractMemberChain(node) {
  const parts = [];
  let current = node;
  while (current && current.type === "MemberExpression" && !current.computed) {
    if (current.property?.type !== "Identifier") {
      return null;
    }
    parts.unshift(current.property.name);
    current = unwrapExpression(current.object);
  }
  if (current?.type === "Identifier") {
    parts.unshift(current.name);
    return parts;
  }
  return null;
}

function collectAnimatedValueNames(context) {
  const names = new Set();
  const ast = context.sourceCode?.ast;
  if (!ast) return names;
  function visit(node) {
    if (!node || typeof node !== "object") return;
    if (
      node.type === "VariableDeclarator" &&
      node.id?.type === "Identifier" &&
      node.init
    ) {
      const init = unwrapExpression(node.init);
      const callee = init?.type === "CallExpression" ? unwrapExpression(init.callee) : null;
      if (callee?.type === "Identifier" && callee.name === "createAnimatedValue") {
        names.add(node.id.name);
      }
    }
    for (const key of Object.keys(node)) {
      if (key === "parent") continue;
      const child = node[key];
      if (Array.isArray(child)) {
        for (const item of child) {
          if (item && typeof item.type === "string") visit(item);
        }
      } else if (child && typeof child.type === "string") {
        visit(child);
      }
    }
  }
  visit(ast);
  return names;
}

export default {
  meta: {
    name: "nsh",
  },
  rules: {
    "no-raf": {
      meta: {
        type: "problem",
        docs: {
          description: "禁止使用 requestAnimationFrame / cancelAnimationFrame，改用 NSH 原生动画图",
        },
        schema: [],
      },
      create(context) {
        const RAF_NAMES = new Set(["requestAnimationFrame", "cancelAnimationFrame"]);
        const GLOBAL_HOSTS = new Set(["globalThis", "window", "self"]);
        return {
          CallExpression(node) {
            const callee = unwrapExpression(node.callee);
            let matchedName = null;
            if (callee?.type === "Identifier" && RAF_NAMES.has(callee.name)) {
              matchedName = callee.name;
            } else if (
              callee?.type === "MemberExpression" &&
              !callee.computed &&
              callee.property?.type === "Identifier" &&
              RAF_NAMES.has(callee.property.name)
            ) {
              const host = unwrapExpression(callee.object);
              if (host?.type === "Identifier" && GLOBAL_HOSTS.has(host.name)) {
                matchedName = `${host.name}.${callee.property.name}`;
              }
            }
            if (!matchedName) {
              return;
            }
            context.report({
              node,
              message: [
                `禁止在 NSH TSX 中使用 ${matchedName}；QuickJS 逐帧回调会持续唤醒 Engine 线程并提交 MountBatch。`,
                "推荐写法（按场景选择）：",
                "  // 1. 连续过渡/入退场/物理动画：使用原生 Animated / createMotion 或 CSS transitionProperty",
                '  import { Animated, createAnimatedValue } from "nsh";',
                "  Animated.timing(createAnimatedValue(0), { toValue: 1, duration: 180 }).start();",
                "  // 2. 需等待布局/挂载后触发一次性动作：使用 <View onLayout={...} /> 或 ref 挂载回调",
                "  // 3. packages/domain/ 层切勿通过 rAF 管理渲染时序，应仅输出状态与目标几何由 UI 层过渡",
              ].join("\n"),
            });
          },
        };
      },
    },

    "no-destructured-props": {
      meta: {
        type: "problem",
        docs: {
          description: "禁止在组件函数参数中直接解构 props，避免丢失 NSH 响应式绑定",
        },
        schema: [],
      },
      create(context) {
        const PASCAL_CASE = /^[A-Z][A-Za-z0-9_]*$/;
        function getFirstParamPattern(fnNode) {
          const first = fnNode?.params?.[0];
          if (!first) return null;
          if (first.type === "ObjectPattern") return first;
          if (first.type === "AssignmentPattern" && first.left?.type === "ObjectPattern") {
            return first.left;
          }
          return null;
        }
        function report(node, componentName) {
          context.report({
            node,
            message: [
              `禁止在组件 ${componentName} 的参数中解构 props；NSH 组件只执行一次，参数解构会固化初始值并丢失响应式更新。`,
              "推荐写法（在 JSX 或闭包内读取 props，透传其余属性使用 split）：",
              '  import { split, Text, type TextProps } from "nsh";',
              `  export function ${componentName}(props: TextProps & { strong?: boolean }) {`,
              '    const [own, rest] = split(props, ["strong"]);',
              '    return <Text {...rest} class={own.strong ? "font-semibold" : "font-normal"} />;',
              "  }",
            ].join("\n"),
          });
        }
        return {
          FunctionDeclaration(node) {
            if (node.id?.type !== "Identifier" || !PASCAL_CASE.test(node.id.name)) {
              return;
            }
            const pattern = getFirstParamPattern(node);
            if (pattern) {
              report(pattern, node.id.name);
            }
          },
          VariableDeclarator(node) {
            if (node.id?.type !== "Identifier" || !PASCAL_CASE.test(node.id.name)) {
              return;
            }
            const init = unwrapExpression(node.init);
            if (
              init &&
              (init.type === "ArrowFunctionExpression" || init.type === "FunctionExpression")
            ) {
              const pattern = getFirstParamPattern(init);
              if (pattern) {
                report(pattern, node.id.name);
              }
            }
          },
        };
      },
    },

    "no-array-map-in-jsx": {
      meta: {
        type: "problem",
        docs: {
          description: "禁止在 JSX 子节点中直接调用 .map() 渲染列表，改用 <Each> 或虚拟化 <List>",
        },
        schema: [],
      },
      create(context) {
        return {
          JSXExpressionContainer(node) {
            const parentType = node.parent?.type;
            if (parentType !== "JSXElement" && parentType !== "JSXFragment") {
              return;
            }
            const expr = unwrapExpression(node.expression);
            if (!expr || expr.type !== "CallExpression") {
              return;
            }
            const callee = unwrapExpression(expr.callee);
            if (
              callee?.type === "MemberExpression" &&
              !callee.computed &&
              callee.property?.type === "Identifier" &&
              callee.property.name === "map"
            ) {
              context.report({
                node: expr,
                message: [
                  "禁止在 JSX 子节点中直接调用 .map(...) 渲染列表；每次依赖变化都会销毁并重建整组节点。",
                  "推荐写法（短集合用 <Each>，可增长长列表用虚拟化 <List>）：",
                  "  <Each of={items()} key={(item) => item.id}>",
                  "    {(item) => <Row item={item()} />}",
                  "  </Each>",
                  "  // 长列表：",
                  "  <List each={items()} keyExtractor={(item) => item.id} estimatedItemSize={52}>",
                  "    {(item) => <Row item={item()} />}",
                  "  </List>",
                ].join("\n"),
              });
            }
          },
        };
      },
    },

    "no-remount-each": {
      meta: {
        type: "problem",
        docs: {
          description: "禁止使用 <Each of={[...]}> 强制销毁重建子树",
        },
        schema: [],
      },
      create(context) {
        return {
          JSXOpeningElement(node) {
            if (node.name?.type !== "JSXIdentifier" || node.name.name !== "Each") {
              return;
            }
            const ofAttr = (node.attributes || []).find(
              (attr) => attr.type === "JSXAttribute" && attr.name?.name === "of",
            );
            if (!ofAttr || ofAttr.value?.type !== "JSXExpressionContainer") {
              return;
            }
            const expr = unwrapExpression(ofAttr.value.expression);
            if (expr?.type === "ArrayExpression") {
              context.report({
                node: ofAttr,
                message: [
                  "禁止使用 <Each of={[...]}> 强制销毁并重挂载子树；请保持组件实例稳定挂载或使用正确的条件/列表原语。",
                  "推荐写法（按场景选择）：",
                  "  // 1. 仅局部数据变化：直接渲染组件，通过函数 getter 属性更新字段",
                  "  <Section batch={() => props.data.batch} count={() => props.data.count} />",
                  "  // 2. 需要条件显示或互斥切换：使用 <If when={cond()} else={<B />}><A /></If>",
                  "  // 3. 确实是动态多条目集合：传入真实的数组信号，而非单元素常量数组 [key]",
                ].join("\n"),
              });
            }
          },
        };
      },
    },

    "no-state-in-list-cell": {
      meta: {
        type: "problem",
        docs: {
          description: "禁止在 <List> 虚拟列表行渲染函数内创建 signal()，避免 Cell 复用串状态",
        },
        schema: [],
      },
      create(context) {
        function findSignalCalls(node, found) {
          if (!node || typeof node !== "object") {
            return;
          }
          if (node.type === "CallExpression") {
            const callee = unwrapExpression(node.callee);
            if (callee?.type === "Identifier" && callee.name === "signal") {
              found.push(node);
            }
          }
          for (const key of Object.keys(node)) {
            if (key === "parent") continue;
            const child = node[key];
            if (Array.isArray(child)) {
              for (const item of child) {
                if (item && typeof item.type === "string") {
                  findSignalCalls(item, found);
                }
              }
            } else if (child && typeof child.type === "string") {
              findSignalCalls(child, found);
            }
          }
        }
        return {
          JSXElement(node) {
            const name = node.openingElement?.name;
            if (name?.type !== "JSXIdentifier" || name.name !== "List") {
              return;
            }
            for (const child of node.children || []) {
              if (child.type !== "JSXExpressionContainer") continue;
              const fn = unwrapExpression(child.expression);
              if (
                !fn ||
                (fn.type !== "ArrowFunctionExpression" && fn.type !== "FunctionExpression")
              ) {
                continue;
              }
              const signalCalls = [];
              findSignalCalls(fn.body, signalCalls);
              for (const call of signalCalls) {
                context.report({
                  node: call,
                  message: [
                    "禁止在 <List> 行渲染函数内创建 signal()；虚拟列表 Cell 会被滚动复用，局部 signal 会把上一行状态带到下一行。",
                    "推荐写法（按条目 id 将状态存入外部 Store/Map）：",
                    "  const expandedIds = signal<Record<string, boolean>>({});",
                    "  <List each={rows()} keyExtractor={(r) => r.id} estimatedItemSize={52}>",
                    "    {(row) => (",
                    "      <Row",
                    "        item={row()}",
                    "        expanded={Boolean(expandedIds()[row().id])}",
                    "        onToggle={() => expandedIds.update((m) => ({ ...m, [row().id]: !m[row().id] }))}",
                    "      />",
                    "    )}",
                    "  </List>",
                  ].join("\n"),
                });
              }
            }
          },
        };
      },
    },

    "no-raw-color-in-class": {
      meta: {
        type: "suggestion",
        docs: {
          description: "禁止在 Tailwind class / classList 中硬编码 #hex / rgb() / hsl() 任意色值，改用主题语义 Token",
        },
        schema: [],
      },
      create(context) {
        const RAW_COLOR_IN_CLASS =
          /\b(?:bg|text|border|ring|fill|stroke|from|via|to|decoration|outline|shadow)-\[(?:#[0-9a-fA-F]{3,8}|(?:rgba?|hsla?|oklch)\([^\]]+\))\]/;
        function checkStringValue(node, raw) {
          if (typeof raw !== "string") return;
          const match = raw.match(RAW_COLOR_IN_CLASS);
          if (!match) return;
          context.report({
            node,
            message: [
              `禁止在 class 中硬编码任意色值 \`${match[0]}\`；硬编码颜色会破坏浅/深色模式与主题动态切换。`,
              "推荐写法（使用 nsh.json 语义 Token，缺失角色先补充到 theme.cssVars）：",
              '  <View class="bg-popover text-foreground border-border" />',
              '  // 若需透明度修饰：',
              '  <View class="bg-primary/15 text-primary" />',
            ].join("\n"),
          });
        }
        return {
          JSXAttribute(node) {
            const attrName = node.name?.type === "JSXIdentifier" ? node.name.name : "";
            if (attrName !== "class" && attrName !== "className" && attrName !== "classList") {
              return;
            }
            if (node.value?.type === "Literal") {
              checkStringValue(node.value, node.value.value);
              return;
            }
            if (node.value?.type !== "JSXExpressionContainer") return;
            const expr = unwrapExpression(node.value.expression);
            if (!expr) return;
            if (expr.type === "Literal") {
              checkStringValue(expr, expr.value);
            } else if (expr.type === "TemplateLiteral") {
              for (const quasi of expr.quasis || []) {
                checkStringValue(quasi, quasi.value?.raw);
              }
            } else if (expr.type === "ObjectExpression" && attrName === "classList") {
              for (const prop of expr.properties || []) {
                if (prop.type === "Property" && prop.key?.type === "Literal") {
                  checkStringValue(prop.key, prop.key.value);
                }
              }
            }
          },
        };
      },
    },

    "no-text-outside-text-tag": {
      meta: {
        type: "problem",
        docs: {
          description: "禁止在 <View> / <Scroll> / <Button> 中直接放置裸文本或字面量，必须包裹在 <Text> 内",
        },
        schema: [],
      },
      create(context) {
        const NON_TEXT_CONTAINERS = new Set(["View", "Scroll", "Button", "Pressable"]);
        function report(node, tag) {
          context.report({
            node,
            message: [
              `禁止在 <${tag}> 中直接放置裸文本或字符串/数字字面量；NSH 中非 <Text> 节点内的文本不会显示或直接触发构建失败。`,
              "推荐写法：",
              `  <${tag}>`,
              '    <Text class="text-sm text-foreground">内容</Text>',
              `  </${tag}>`,
            ].join("\n"),
          });
        }
        return {
          JSXElement(node) {
            const name = node.openingElement?.name;
            if (name?.type !== "JSXIdentifier" || !NON_TEXT_CONTAINERS.has(name.name)) {
              return;
            }
            const tag = name.name;
            for (const child of node.children || []) {
              if (child.type === "JSXText" && child.value.trim().length > 0) {
                report(child, tag);
              } else if (child.type === "JSXExpressionContainer") {
                const expr = unwrapExpression(child.expression);
                if (
                  (expr?.type === "Literal" &&
                    (typeof expr.value === "string" || typeof expr.value === "number")) ||
                  expr?.type === "TemplateLiteral"
                ) {
                  report(child, tag);
                }
              }
            }
          },
        };
      },
    },

    "no-conditional-jsx-rebuild": {
      meta: {
        type: "suggestion",
        docs: {
          description: "禁止在 JSX 子节点中用 && 或三元运算符直接切换大块 JSX，改用 <If> 避免状态丢失与重复重建",
        },
        schema: [],
      },
      create(context) {
        function hasJsxNode(node) {
          const expr = unwrapExpression(node);
          return expr?.type === "JSXElement" || expr?.type === "JSXFragment";
        }
        return {
          JSXExpressionContainer(node) {
            const parentType = node.parent?.type;
            if (parentType !== "JSXElement" && parentType !== "JSXFragment") {
              return;
            }
            const expr = unwrapExpression(node.expression);
            if (!expr) return;
            const isRebuild =
              (expr.type === "LogicalExpression" &&
                expr.operator === "&&" &&
                hasJsxNode(expr.right)) ||
              (expr.type === "ConditionalExpression" &&
                (hasJsxNode(expr.consequent) || hasJsxNode(expr.alternate)));
            if (!isRebuild) return;
            context.report({
              node: expr,
              message: [
                "禁止在 JSX 子节点中使用 `cond && <A />` 或 `cond ? <A /> : <B />`；依赖变化时会整棵销毁并重建分支、丢失内部状态。",
                "推荐写法（仅在真假翻转时挂载/卸载，样式微调改用 classList）：",
                "  <If when={visible()} else={<EmptyState />}>",
                "    <ContentPanel />",
                "  </If>",
              ].join("\n"),
            });
          },
        };
      },
    },

    "no-same-ref-signal-set": {
      meta: {
        type: "problem",
        docs: {
          description: "禁止 sig.set(sig()) 原地传回同一引用（NSH signal 默认 === 判等，不会触发任何更新）",
        },
        schema: [],
      },
      create(context) {
        function sameCalleeChain(a, b) {
          const ca = extractMemberChain(unwrapExpression(a));
          const cb = extractMemberChain(unwrapExpression(b));
          if (!ca || !cb || ca.length !== cb.length) return false;
          return ca.every((part, idx) => part === cb[idx]);
        }
        return {
          CallExpression(node) {
            const callee = unwrapExpression(node.callee);
            if (
              callee?.type !== "MemberExpression" ||
              callee.computed ||
              callee.property?.type !== "Identifier" ||
              callee.property.name !== "set" ||
              node.arguments.length !== 1
            ) {
              return;
            }
            const arg = unwrapExpression(node.arguments[0]);
            if (
              arg?.type !== "CallExpression" ||
              arg.arguments.length !== 0 ||
              !sameCalleeChain(callee.object, arg.callee)
            ) {
              return;
            }
            const sigName = extractMemberChain(unwrapExpression(callee.object))?.join(".") ?? "sig";
            context.report({
              node,
              message: [
                `禁止调用 \`${sigName}.set(${sigName}())\`；NSH signal 使用 \`===\` 判等，传入同一引用不会通知任何绑定。`,
                "推荐写法（通过 .update 返回新数组/新对象）：",
                `  ${sigName}.update((prev) => [...prev, nextItem]);`,
              ].join("\n"),
            });
          },
        };
      },
    },

    "no-unbatched-signal-writes": {
      meta: {
        type: "suggestion",
        docs: {
          description: "同一同步代码块内连续多次写入 signal 时必须包裹在 batch() 中，避免触发多次响应式重算与提交",
        },
        schema: [],
      },
      create(context) {
        const animatedNames = collectAnimatedValueNames(context);
        function isInsideBatch(node) {
          let cur = node.parent;
          while (cur) {
            if (cur.type === "CallExpression") {
              const callee = unwrapExpression(cur.callee);
              if (callee?.type === "Identifier" && callee.name === "batch") {
                return true;
              }
            }
            if (
              cur.type === "FunctionDeclaration" ||
              cur.type === "FunctionExpression" ||
              cur.type === "ArrowFunctionExpression"
            ) {
              if (
                cur.parent?.type === "CallExpression" &&
                unwrapExpression(cur.parent.callee)?.type === "Identifier" &&
                unwrapExpression(cur.parent.callee).name === "batch"
              ) {
                return true;
              }
              return false;
            }
            cur = cur.parent;
          }
          return false;
        }

        function getSignalWriteTarget(stmt) {
          if (stmt?.type !== "ExpressionStatement") return null;
          const expr = unwrapExpression(stmt.expression);
          if (!expr || expr.type !== "CallExpression" || expr.arguments.length !== 1) {
            return null;
          }
          const callee = unwrapExpression(expr.callee);
          if (
            callee?.type !== "MemberExpression" ||
            callee.computed ||
            callee.property?.type !== "Identifier" ||
            (callee.property.name !== "set" && callee.property.name !== "update")
          ) {
            return null;
          }
          const chain = extractMemberChain(unwrapExpression(callee.object));
          if (!chain || (chain.length === 1 && animatedNames.has(chain[0]))) {
            return null;
          }
          return { node: expr, target: chain.join(".") };
        }

        return {
          BlockStatement(node) {
            if (isInsideBatch(node)) return;
            let run = [];
            const flush = () => {
              if (run.length >= 2) {
                const distinct = new Set(run.map((r) => r.target));
                if (distinct.size >= 2) {
                  context.report({
                    node: run[0].node,
                    message: [
                      `同一同步块内连续写入了 ${distinct.size} 个 signal（${[...distinct].join(", ")}）；NSH 事件回调不会自动批处理，每次 .set() 都会立即触发下游绑定重算。`,
                      "推荐写法（使用 batch 合并为单次响应式提交）：",
                      '  import { batch } from "nsh";',
                      "  batch(() => {",
                      ...run.map((r) => `    ${r.target}.set(/* ... */);`),
                      "  });",
                    ].join("\n"),
                  });
                }
              }
              run = [];
            };

            for (const stmt of node.body || []) {
              const hit = getSignalWriteTarget(stmt);
              if (hit) {
                run.push(hit);
              } else {
                flush();
              }
            }
            flush();
          },
        };
      },
    },

    "no-effect-signal-write": {
      meta: {
        type: "suggestion",
        docs: {
          description: "避免在 effect() 内同步写入 signal（派生状态应改用 computed()，避免双轮收敛或死循环）",
        },
        schema: [],
      },
      create(context) {
        const animatedNames = collectAnimatedValueNames(context);
        function findDirectSignalWrites(node, out) {
          if (!node || typeof node !== "object") return;
          if (
            node.type === "FunctionDeclaration" ||
            node.type === "FunctionExpression" ||
            node.type === "ArrowFunctionExpression"
          ) {
            return;
          }
          if (node.type === "CallExpression" && node.arguments.length === 1) {
            const callee = unwrapExpression(node.callee);
            if (
              callee?.type === "MemberExpression" &&
              !callee.computed &&
              callee.property?.type === "Identifier" &&
              (callee.property.name === "set" || callee.property.name === "update")
            ) {
              const chain = extractMemberChain(unwrapExpression(callee.object));
              if (chain && !(chain.length === 1 && animatedNames.has(chain[0]))) {
                out.push({ node, target: chain.join(".") });
              }
            }
          }
          for (const key of Object.keys(node)) {
            if (key === "parent") continue;
            const child = node[key];
            if (Array.isArray(child)) {
              for (const item of child) {
                if (item && typeof item.type === "string") findDirectSignalWrites(item, out);
              }
            } else if (child && typeof child.type === "string") {
              findDirectSignalWrites(child, out);
            }
          }
        }

        return {
          CallExpression(node) {
            const callee = unwrapExpression(node.callee);
            if (callee?.type !== "Identifier" || callee.name !== "effect") {
              return;
            }
            const fn = unwrapExpression(node.arguments?.[0]);
            if (
              !fn ||
              (fn.type !== "ArrowFunctionExpression" && fn.type !== "FunctionExpression")
            ) {
              return;
            }
            const writes = [];
            findDirectSignalWrites(fn.body, writes);
            for (const w of writes) {
              context.report({
                node: w.node,
                message: [
                  `避免在 effect() 内同步写入 \`${w.target}\`；用 effect 同步派生状态会额外触发第二轮响应式收敛，且读写交叉易导致死循环。`,
                  "推荐写法（按场景选择）：",
                  "  // 1. 派生值：改用 computed，同一轮内一次收敛",
                  '  import { computed, resource } from "nsh";',
                  "  const derived = computed(() => source() * 2);",
                  "  // 2. 依赖变化后异步加载：改用 resource，自动丢弃过期请求",
                  "  const session = resource(cardId, (id) => bindCardSession(id));",
                  "  // 3. 上下文切换自动复位开关：记录上下文 key，不用 effect 清零",
                  "  const openedKey = signal<string | null>(null);",
                  "  const menuOpen = computed(() => openedKey() === currentKey());",
                ].join("\n"),
              });
            }
          },
        };
      },
    },

    "no-swallowed-catch": {
      meta: {
        type: "problem",
        docs: {
          description: "禁止空的 catch 块或空的 .catch(() => {}) 静默吞掉异常",
        },
        schema: [],
      },
      create(context) {
        const hasStatement = (block) =>
          block &&
          block.type === "BlockStatement" &&
          block.body.some((stmt) => stmt.type !== "EmptyStatement");
        const message = [
          "禁止使用空 catch 块或空 `.catch(() => {})` 静默吞掉异常（仅写注释也不允许）。",
          "推荐写法：",
          "  // 1. 记录诊断日志或向上下文错误通道上报，必要时附带显式降级：",
          "  try {",
          "    nativeApp.SystemHost.writePreference(...);",
          "  } catch (error) {",
          '    console.warn("[domain] writePreference failed:", error);',
          "  }",
          "  // 2. Promise 错误交由错误处理回调：",
          "  void task.catch((error: unknown) => onError(String(error)));",
        ].join("\n");
        return {
          CatchClause(node) {
            if (!hasStatement(node.body)) {
              context.report({ node, message });
            }
          },
          CallExpression(node) {
            const callee = node.callee;
            if (
              callee?.type !== "MemberExpression" ||
              callee.computed ||
              callee.property?.type !== "Identifier" ||
              callee.property.name !== "catch"
            ) {
              return;
            }
            const handler = node.arguments?.[0];
            if (
              handler &&
              (handler.type === "ArrowFunctionExpression" || handler.type === "FunctionExpression") &&
              handler.body?.type === "BlockStatement" &&
              !hasStatement(handler.body)
            ) {
              context.report({ node: handler, message });
            }
          },
        };
      },
    },
  },
};
