import React from "react";

import { CameraFrame, Path } from "../types";

export default function NavigationView({
  mode,
  frame,
  path,
  connected,
}: {
  mode: "navigation" | "path";
  frame: CameraFrame | null;
  path: Path | null;
  connected: boolean;
}): React.JSX.Element {
  const [size, setSize] = React.useState<[number, number]>([1, 1]);
  const [angle, setAngle] = React.useState<[number, number]>([0.7, 0.5]);
  const drag = React.useRef<[number, number] | null>(null);
  const overlay = frame?.navigation_overlay;
  const pts = path?.points3d ?? [];
  const center = [0, 1, 2].map((i) =>
    pts.length > 0 ? pts.reduce((sum, p) => sum + p[i]!, 0) / pts.length : 0,
  );
  const scale =
    Math.max(1e-6, ...pts.flatMap((p) => p.map((v, i) => Math.abs(v - center[i]!)))) * 2.8;
  const project = (p: number[]) => {
    const x = p[0]! - center[0]!,
      y = p[1]! - center[1]!,
      z = p[2]! - center[2]!;
    const a = angle[0],
      b = angle[1];
    const h = x * Math.sin(a) + y * Math.cos(a);
    return [
      150 + (220 * (x * Math.cos(a) - y * Math.sin(a))) / scale,
      120 - (220 * (z * Math.cos(b) - h * Math.sin(b))) / scale,
    ];
  };
  const line = (points: number[][]) => points.map((p) => project(p).join(",")).join(" ");
  return mode === "navigation" ? (
    <div className="navigation-panel">
      <div className="navigation-status">
        {!connected ? "Disconnected" : `Projection: ${overlay?.status ?? "unavailable"}`} · Planned
        path overlay
      </div>
      <div className="camera-view is-full navigation-image">
        {frame && connected ? (
          <>
            <img
              src={frame.src}
              alt="Navigation camera"
              onLoad={(e) => {
                setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight]);
              }}
            />
            {overlay?.status === "verified" && (
              <svg
                viewBox={`0 0 ${size[0]} ${size[1]}`}
                preserveAspectRatio="xMidYMid meet"
                aria-label="Projected planned path"
              >
                {overlay.lines.map((l, i) => (
                  <polyline
                    key={i}
                    points={l.map(([u, v]) => `${u * size[0]},${v * size[1]}`).join(" ")}
                    fill="none"
                    stroke="#00e5ff"
                    strokeWidth={Math.max(size[0], size[1]) / 180}
                  />
                ))}
                {overlay.points.map((p) => (
                  <circle
                    key={p.index}
                    cx={p.u * size[0]}
                    cy={p.v * size[1]}
                    r={Math.max(size[0], size[1]) / 120}
                    fill="#ffdb4d"
                  />
                ))}
              </svg>
            )}
          </>
        ) : (
          <div className="camera-placeholder">
            {connected ? "Waiting for camera feed" : "Camera disconnected"}
          </div>
        )}
      </div>
    </div>
  ) : (
    <div className="navigation-panel">
      <div className="navigation-status">
        {!connected ? "Disconnected · " : ""}Planned path (m) · {path?.frameId ?? "unknown frame"} ·
        Drag to rotate · yellow: points, red: final planned point
      </div>
      {pts.length > 0 ? (
        <svg
          className="path-3d"
          viewBox="0 0 300 240"
          aria-label="Three dimensional planned path"
          onPointerDown={(e) => {
            drag.current = [e.clientX, e.clientY];
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (drag.current) {
              const dx = e.clientX - drag.current[0],
                dy = e.clientY - drag.current[1];
              drag.current = [e.clientX, e.clientY];
              setAngle(([a, b]) => [a + dx * 0.01, b + dy * 0.01]);
            }
          }}
          onPointerUp={() => {
            drag.current = null;
          }}
          onPointerCancel={() => {
            drag.current = null;
          }}
        >
          {[
            [1, 0, 0, "X"],
            [0, 1, 0, "Y"],
            [0, 0, 1, "Z"],
          ].map(([x, y, z, label]) => {
            const end = [
              center[0]! + (Number(x) * scale) / 3,
              center[1]! + (Number(y) * scale) / 3,
              center[2]! + (Number(z) * scale) / 3,
            ];
            const [ex, ey] = project(end);
            return (
              <g key={String(label)}>
                <polyline points={line([center, end])} stroke="#8896a5" fill="none" />
                <text x={ex} y={ey} fill="#cbd5df" fontSize="11">
                  {label}
                </text>
              </g>
            );
          })}
          <polyline points={line(pts)} fill="none" stroke="#00e5ff" strokeWidth="2" />
          {pts.map((p, i) => {
            const [x, y] = project(p);
            return (
              <circle
                key={i}
                cx={x}
                cy={y}
                r={i === pts.length - 1 ? 4 : 2}
                fill={i === pts.length - 1 ? "#ff6262" : "#ffdb4d"}
              >
                <title>{`(${p.map((v) => v.toFixed(2)).join(", ")}) m`}</title>
              </circle>
            );
          })}
        </svg>
      ) : (
        <div className="camera-placeholder">Waiting for a 3D planned path</div>
      )}
    </div>
  );
}
