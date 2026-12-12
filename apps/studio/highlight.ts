/**
 */

import type { EditorDecoration, EditorToken } from "nsh/base";

const STRUCTURE_WORDS = new Set([
  "h1",
  "h2",
  "h3",
  "h4",
  "scene",
  "view",
  "between",
  "closest",
  "vary",
  "patch",
  "topic",
  "card",
  "section",
]);

const ENTITY_WORDS = new Set([
  "point",
  "segment",
  "line",
  "ray",
  "circle",
  "arc",
  "polygon",
  "angle",
  "tex",
  "text",
  "function",
  "vector",
  "box",
  "trace",
  "table",
  "say",
  "dot",
  "bar_graph",
  "integral",
  "upper_sum",
  "lower_sum",
  "sphere",
  "cube",
  "plane",
  "polyhedron",
  "cone",
  "cylinder",
  "point_3d",
  "segment_3d",
  "cube_3d",
  "sphere_3d",
  "plane_3d",
  "vector_3d",
  "curve_3d",
  "implicit",
  "inequality",
  "locus",
  "turtle",
  "slider",
  "ruler",
  "list_array",
  "histogram",
  "boxplot",
  "pie",
  "scatter",
  "surface",
  "curve3d",
  "line3d",
  "vector3d",
  "image",
  "predict_input",
  "predict_choice",
  "predict_drag",
]);

const ANIMATION_WORDS = new Set([
  "indicate",
  "circumscribe",
  "write",
  "fade_in",
  "fade_out",
  "connect",
  "camera_fit",
  "camera_focus",
  "tween",
  "wait_drag",
  "wait_choice",
  "wait_input",
  "at_keyword",
  "at_ms",
  "part",
  "show",
  "hide",
]);

function isIdentStart(ch: number): boolean {
  return (
    (ch >= 65 && ch <= 90) ||
    (ch >= 97 && ch <= 122) ||
    ch === 95
  );
}

function isIdentPart(ch: number): boolean {
  return isIdentStart(ch) || (ch >= 48 && ch <= 57);
}

/** 扫描 TutorLang 脚本，生成结构体、几何原语、动效动词及关键字参数的语义高亮。 */
export function computeTutorDecorations(source: string): EditorDecoration[] {
  const out: EditorDecoration[] = [];
  const lines = source.split("\n");
  let tripleQuote: string | null = null;

  for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
    const line = lines[lineIdx];
    const len = line.length;
    let i = 0;

    while (i < len) {
      if (tripleQuote !== null) {
        if (line.startsWith(tripleQuote, i)) {
          i += 3;
          tripleQuote = null;
          continue;
        }
        i++;
        continue;
      }

      const ch = line[i];
      if (ch === "#") break;

      if (ch === '"' || ch === "'") {
        const tri = ch + ch + ch;
        if (line.startsWith(tri, i)) {
          tripleQuote = tri;
          i += 3;
          continue;
        }
        const quote = ch;
        i++;
        while (i < len) {
          if (line[i] === "\\") {
            i += 2;
            continue;
          }
          if (line[i] === quote) {
            i++;
            break;
          }
          i++;
        }
        continue;
      }

      const code = line.charCodeAt(i);
      if (isIdentStart(code)) {
        const start = i;
        i++;
        while (i < len && isIdentPart(line.charCodeAt(i))) {
          i++;
        }
        const word = line.slice(start, i);

        // 跳过字符串前缀 r"..." / f"..."
        if ((word === "r" || word === "f" || word === "u" || word === "b") && (line[i] === '"' || line[i] === "'")) {
          continue;
        }

        // 检查是否为关键字参数 name=...
        let after = i;
        while (after < len && line[after] === " ") after++;
        const isKwarg = line[after] === "=" && line[after + 1] !== "=";

        let token: EditorToken | null = null;
        if (isKwarg) {
          token = "attr";
        } else if (STRUCTURE_WORDS.has(word)) {
          token = "keyword";
        } else if (ENTITY_WORDS.has(word)) {
          token = "title";
        } else if (ANIMATION_WORDS.has(word)) {
          token = "built";
        }

        if (token) {
          out.push({
            range: {
              start: { line: lineIdx, column: start },
              end: { line: lineIdx, column: i },
            },
            token,
          });
        }
        continue;
      }

      i++;
    }
  }

  return out;
}
