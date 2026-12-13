import { useCallback, useEffect, useRef, useState } from "react";
import { apiUrl } from "../platform";

export interface GeometryQuadEditorLabels {
  hint: string;
  applyBtn: string;
  resetBtn: string;
  closeBtn: string;
  tl: string;
  tr: string;
  br: string;
  bl: string;
}

export interface GeometryQuadEditorProps {
  pageId: string;
  imageWidth: number;
  imageHeight: number;
  imageVersion: number;
  initialCorners: [number, number][];
  busy: boolean;
  labels: GeometryQuadEditorLabels;
  onApply: (corners: [number, number][]) => Promise<void>;
  onClose: () => void;
}

type Point = [number, number];

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value));
}

function cloneCorners(corners: Point[]): Point[] {
  return corners.map(([x, y]) => [x, y] as Point);
}

function lerpPoint(a: Point, b: Point, t: number): Point {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

export function GeometryQuadEditor({
  pageId,
  imageWidth,
  imageHeight,
  imageVersion,
  initialCorners,
  busy,
  labels,
  onApply,
  onClose,
}: GeometryQuadEditorProps) {
  const [corners, setCorners] = useState<Point[]>(() =>
    cloneCorners(initialCorners)
  );
  const [activeIdx, setActiveIdx] = useState<number | null>(null);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const draggingRef = useRef<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const w = Math.max(1, Math.round(imageWidth));
  const h = Math.max(1, Math.round(imageHeight));

  useEffect(() => {
    setCorners(cloneCorners(initialCorners));
    draggingRef.current = null;
    setDraggingIdx(null);
    setActiveIdx(null);
  }, [pageId, initialCorners]);

  const moveCorner = useCallback(
    (idx: number, x: number, y: number) => {
      setCorners((prev) =>
        prev.map((corner, i) =>
          i === idx
            ? ([
                clamp(Math.round(x), 0, w - 1),
                clamp(Math.round(y), 0, h - 1),
              ] as Point)
            : corner
        )
      );
    },
    [w, h]
  );

  const nudgeCorner = useCallback(
    (idx: number, dx: number, dy: number) => {
      setCorners((prev) =>
        prev.map((corner, i) =>
          i === idx
            ? ([
                clamp(corner[0] + dx, 0, w - 1),
                clamp(corner[1] + dy, 0, h - 1),
              ] as Point)
            : corner
        )
      );
    },
    [w, h]
  );

  const hitR = Math.max(18, Math.round(Math.min(w, h) * 0.032));
  const visR = Math.max(8, Math.round(Math.min(w, h) * 0.013));
  const fontSize = Math.max(12, Math.round(Math.min(w, h) * 0.022));
  const nudgeBase = Math.max(2, Math.round(Math.min(w, h) * 0.005));

  const tl = corners[0];
  const tr = corners[1];
  const br = corners[2];
  const bl = corners[3];
  const third = 1 / 3;
  const twoThirds = 2 / 3;
  const gridLines: [Point, Point][] = [
    [lerpPoint(tl, bl, third), lerpPoint(tr, br, third)],
    [lerpPoint(tl, bl, twoThirds), lerpPoint(tr, br, twoThirds)],
    [lerpPoint(tl, tr, third), lerpPoint(bl, br, third)],
    [lerpPoint(tl, tr, twoThirds), lerpPoint(bl, br, twoThirds)],
  ];
  const cornerLabels = [labels.tl, labels.tr, labels.br, labels.bl];
  const maskPath = `M 0 0 H ${w} V ${h} H 0 Z M ${tl[0]} ${tl[1]} L ${tr[0]} ${tr[1]} L ${br[0]} ${br[1]} L ${bl[0]} ${bl[1]} Z`;
  const polygonPoints = corners.map(([x, y]) => `${x},${y}`).join(" ");

  return (
    <div className="geo-quad-editor">
      <div className="geo-quad-controls">
        <span className="geo-quad-hint">{labels.hint}</span>
        <div className="geo-quad-actions">
          <button
            type="button"
            className="geo-quad-btn primary"
            disabled={busy}
            onClick={() => void onApply(corners)}
          >
            {labels.applyBtn}
          </button>
          <button
            type="button"
            className="geo-quad-btn"
            disabled={busy}
            onClick={() => setCorners(cloneCorners(initialCorners))}
          >
            {labels.resetBtn}
          </button>
          <button
            type="button"
            className="geo-quad-btn"
            onClick={onClose}
          >
            {labels.closeBtn}
          </button>
        </div>
      </div>
      <div className="geo-quad-canvas">
        <img
          src={apiUrl(
            `/api/pages/${encodeURIComponent(pageId)}/image?view=archival&v=${imageVersion}`
          )}
          draggable={false}
          alt=""
          className="geo-quad-img"
        />
        <svg
          ref={svgRef}
          viewBox={`0 0 ${w} ${h}`}
          preserveAspectRatio="none"
          className="geo-quad-svg"
        >
          <path
            d={maskPath}
            fill="rgba(0, 0, 0, 0.45)"
            fillRule="evenodd"
            pointerEvents="none"
          />
          {gridLines.map(([a, b], idx) => (
            <line
              key={idx}
              x1={a[0]}
              y1={a[1]}
              x2={b[0]}
              y2={b[1]}
              className="geo-quad-grid"
              pointerEvents="none"
            />
          ))}
          <polygon
            points={polygonPoints}
            className="geo-quad-outline"
            fill="none"
            pointerEvents="none"
          />
          {corners.map(([x, y], idx) => {
            const isLeft = idx === 0 || idx === 3;
            const isTop = idx === 0 || idx === 1;
            return (
              <g
                key={idx}
                className={`geo-quad-handle${activeIdx === idx ? " active" : ""}`}
                tabIndex={0}
                role="slider"
                aria-label={cornerLabels[idx]}
                aria-valuemin={0}
                aria-valuemax={Math.max(w, h)}
                aria-valuetext={`${x}, ${y}`}
                style={{ cursor: draggingIdx === idx ? "grabbing" : "grab" }}
                onFocus={() => setActiveIdx(idx)}
                onBlur={() =>
                  setActiveIdx((prev) => (prev === idx ? null : prev))
                }
                onPointerDown={(event) => {
                  event.preventDefault();
                  event.currentTarget.setPointerCapture(event.pointerId);
                  event.currentTarget.focus();
                  draggingRef.current = idx;
                  setDraggingIdx(idx);
                  setActiveIdx(idx);
                }}
                onPointerMove={(event) => {
                  if (draggingRef.current !== idx || !svgRef.current) {
                    return;
                  }
                  const rect = svgRef.current.getBoundingClientRect();
                  if (rect.width <= 0 || rect.height <= 0) {
                    return;
                  }
                  moveCorner(
                    idx,
                    ((event.clientX - rect.left) / rect.width) * w,
                    ((event.clientY - rect.top) / rect.height) * h
                  );
                }}
                onPointerUp={(event) => {
                  if (draggingRef.current !== idx) {
                    return;
                  }
                  if (event.currentTarget.hasPointerCapture(event.pointerId)) {
                    event.currentTarget.releasePointerCapture(event.pointerId);
                  }
                  draggingRef.current = null;
                  setDraggingIdx(null);
                }}
                onPointerCancel={(event) => {
                  if (draggingRef.current !== idx) {
                    return;
                  }
                  if (event.currentTarget.hasPointerCapture(event.pointerId)) {
                    event.currentTarget.releasePointerCapture(event.pointerId);
                  }
                  draggingRef.current = null;
                  setDraggingIdx(null);
                }}
                onKeyDown={(event) => {
                  const step = nudgeBase * (event.shiftKey ? 5 : 1);
                  let dx = 0;
                  let dy = 0;
                  if (event.key === "ArrowLeft") {
                    dx = -step;
                  } else if (event.key === "ArrowRight") {
                    dx = step;
                  } else if (event.key === "ArrowUp") {
                    dy = -step;
                  } else if (event.key === "ArrowDown") {
                    dy = step;
                  } else {
                    return;
                  }
                  event.preventDefault();
                  nudgeCorner(idx, dx, dy);
                }}
              >
                <circle
                  cx={x}
                  cy={y}
                  r={hitR}
                  fill="transparent"
                  style={{ cursor: draggingIdx === idx ? "grabbing" : "grab" }}
                />
                <circle
                  cx={x}
                  cy={y}
                  r={visR}
                  className="geo-quad-handle-dot"
                />
                <text
                  x={
                    isLeft
                      ? Math.min(w - visR, x + visR + 8)
                      : Math.max(visR, x - visR - 8)
                  }
                  y={
                    isTop
                      ? Math.min(h - visR, y + visR + fontSize)
                      : Math.max(visR + fontSize, y - visR - 8)
                  }
                  textAnchor={isLeft ? "start" : "end"}
                  fontSize={fontSize}
                  className="geo-quad-handle-label"
                >
                  {cornerLabels[idx]}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
