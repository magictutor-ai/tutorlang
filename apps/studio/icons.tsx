/**
 */

import Add01Icon from "@hugeicons/core-free-icons/Add01Icon";
import AlertCircleIcon from "@hugeicons/core-free-icons/AlertCircleIcon";
import ArrowDown01Icon from "@hugeicons/core-free-icons/ArrowDown01Icon";
import ArrowRight01Icon from "@hugeicons/core-free-icons/ArrowRight01Icon";
import Cancel01Icon from "@hugeicons/core-free-icons/Cancel01Icon";
import FileAddIcon from "@hugeicons/core-free-icons/FileAddIcon";
import FileScriptIcon from "@hugeicons/core-free-icons/FileScriptIcon";
import FloppyDiskIcon from "@hugeicons/core-free-icons/FloppyDiskIcon";
import Folder01Icon from "@hugeicons/core-free-icons/Folder01Icon";
import FolderAddIcon from "@hugeicons/core-free-icons/FolderAddIcon";
import FolderOpenIcon from "@hugeicons/core-free-icons/FolderOpenIcon";
import HierarchyIcon from "@hugeicons/core-free-icons/HierarchyIcon";
import LayoutBottomIcon from "@hugeicons/core-free-icons/LayoutBottomIcon";
import Maximize01Icon from "@hugeicons/core-free-icons/Maximize01Icon";
import Minimize01Icon from "@hugeicons/core-free-icons/Minimize01Icon";
import Moon02Icon from "@hugeicons/core-free-icons/Moon02Icon";
import PlayIcon from "@hugeicons/core-free-icons/PlayIcon";
import RefreshIcon from "@hugeicons/core-free-icons/RefreshIcon";
import Search01Icon from "@hugeicons/core-free-icons/Search01Icon";
import SidebarLeftIcon from "@hugeicons/core-free-icons/SidebarLeftIcon";
import Sun01Icon from "@hugeicons/core-free-icons/Sun01Icon";
import { Canvas, type CanvasRenderingContext2D, Path2D } from "nsh";

type HugeiconAttrs = { readonly [key: string]: string | number };
type HugeiconNode = readonly [string, HugeiconAttrs];
type HugeiconData = readonly HugeiconNode[];

export type StudioIconName =
  | "folder"
  | "folder-open"
  | "folder-plus"
  | "file-plus"
  | "file-tutor"
  | "chevron-right"
  | "chevron-down"
  | "sidebar"
  | "panel-bottom"
  | "play"
  | "save"
  | "plus"
  | "search"
  | "error-circle"
  | "maximize"
  | "minimize"
  | "close"
  | "sun"
  | "moon"
  | "refresh"
  | "outline";

const HUGEICONS_MAP: Record<StudioIconName, HugeiconData> = {
  folder: Folder01Icon,
  "folder-open": FolderOpenIcon,
  "folder-plus": FolderAddIcon,
  "file-plus": FileAddIcon,
  "file-tutor": FileScriptIcon,
  "chevron-right": ArrowRight01Icon,
  "chevron-down": ArrowDown01Icon,
  sidebar: SidebarLeftIcon,
  "panel-bottom": LayoutBottomIcon,
  play: PlayIcon,
  save: FloppyDiskIcon,
  plus: Add01Icon,
  search: Search01Icon,
  "error-circle": AlertCircleIcon,
  maximize: Maximize01Icon,
  minimize: Minimize01Icon,
  close: Cancel01Icon,
  sun: Sun01Icon,
  moon: Moon02Icon,
  refresh: RefreshIcon,
  outline: HierarchyIcon,
};

function drawHugeiconNode(
  cx: CanvasRenderingContext2D,
  tag: string,
  attrs: HugeiconAttrs,
  tint: string,
  fallbackStrokeWidth: number,
) {
  const stroke = attrs.stroke;
  const fill = attrs.fill;
  const shouldStroke = stroke !== undefined && stroke !== "none";
  const shouldFill = fill !== undefined && fill !== "none";

  cx.strokeStyle = tint;
  cx.fillStyle = tint;
  cx.lineWidth = Number(attrs.strokeWidth ?? fallbackStrokeWidth);
  cx.lineCap = attrs.strokeLinecap === "butt" || attrs.strokeLinecap === "square" ? attrs.strokeLinecap : "round";
  cx.lineJoin = attrs.strokeLinejoin === "miter" || attrs.strokeLinejoin === "bevel" ? attrs.strokeLinejoin : "round";

  switch (tag) {
    case "path": {
      if (typeof attrs.d !== "string") return;
      const p = new Path2D(attrs.d);
      if (shouldFill) cx.fill(p);
      if (shouldStroke || !shouldFill) cx.stroke(p);
      return;
    }
    case "circle": {
      cx.beginPath();
      cx.arc(Number(attrs.cx ?? 0), Number(attrs.cy ?? 0), Number(attrs.r ?? 0), 0, Math.PI * 2);
      break;
    }
    case "ellipse": {
      cx.beginPath();
      cx.ellipse(
        Number(attrs.cx ?? 0),
        Number(attrs.cy ?? 0),
        Number(attrs.rx ?? 0),
        Number(attrs.ry ?? 0),
        0,
        0,
        Math.PI * 2,
      );
      break;
    }
    case "rect": {
      const rx = Number(attrs.rx ?? attrs.ry ?? 0);
      cx.beginPath();
      cx.roundRect(
        Number(attrs.x ?? 0),
        Number(attrs.y ?? 0),
        Number(attrs.width ?? 0),
        Number(attrs.height ?? 0),
        rx,
      );
      break;
    }
    case "line": {
      cx.beginPath();
      cx.moveTo(Number(attrs.x1 ?? 0), Number(attrs.y1 ?? 0));
      cx.lineTo(Number(attrs.x2 ?? 0), Number(attrs.y2 ?? 0));
      break;
    }
    case "polyline":
    case "polygon": {
      if (typeof attrs.points !== "string") return;
      const pts = attrs.points.trim().split(/[\s,]+/).map(Number);
      if (pts.length < 2) return;
      cx.beginPath();
      cx.moveTo(pts[0], pts[1]);
      for (let i = 2; i < pts.length; i += 2) {
        cx.lineTo(pts[i], pts[i + 1]);
      }
      if (tag === "polygon") cx.closePath();
      break;
    }
    default:
      return;
  }

  if (shouldFill) cx.fill();
  if (shouldStroke || !shouldFill) cx.stroke();
}

export function StudioIcon(props: {
  readonly name: StudioIconName | (() => StudioIconName);
  readonly size?: number;
  readonly color: string | (() => string);
  readonly strokeWidth?: number;
}) {
  const size = props.size ?? 14;
  const fallbackWidth = props.strokeWidth ?? 1.75;
  return (
    <Canvas
      style={{ width: size, height: size, pointerEvents: "none", flexShrink: 0 }}
      draw={(cx, { width }) => {
        const iconName = typeof props.name === "function" ? props.name() : props.name;
        const tint = typeof props.color === "function" ? props.color() : props.color;
        const nodes = HUGEICONS_MAP[iconName];
        cx.scale(width / 24, width / 24);
        for (const [tag, attrs] of nodes) {
          drawHugeiconNode(cx, tag, attrs, tint, fallbackWidth);
        }
      }}
    />
  );
}
