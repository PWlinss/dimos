import * as React from "react";

import { MemoryLocation } from "../types";

interface Props {
  locations: MemoryLocation[];
  worldToPx: (x: number, y: number) => [number, number];
}

export default function MemoryMarkers({ locations, worldToPx }: Props): React.ReactElement {
  return (
    <g className="memory-observation-markers" pointerEvents="none" aria-label="Named locations">
      {locations.filter((location) => location.coordinate_frame === "odom").map((location) => {
        const [x, y] = worldToPx(location.position.x, location.position.y);
        return <g key={`location-${location.id}`} transform={`translate(${x}, ${y})`}>
          <title>{`命名地点观察位置：${location.name}；不是物体 3D 位置`}</title>
          <path d="M 0 -9 L 8 0 L 0 9 L -8 0 Z" fill="#f1b94e" stroke="#171b20" strokeWidth={1.5} />
        </g>;
      })}
    </g>
  );
}
