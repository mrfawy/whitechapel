import React from "react";

function Edge({ id, source, target, spotWidth, crossWidth }) {
  const sourceCenter = source.type === "spot" ? spotWidth / 2 : crossWidth / 2;
  const targetCenter = target.type === "spot" ? spotWidth / 2 : crossWidth / 2;

  return (
    <g key={id}>
      <line
        x1={source.x + sourceCenter}
        y1={source.y + sourceCenter}
        x2={target.x + targetCenter}
        y2={target.y + targetCenter}
        stroke="grey"
        strokeDasharray="4,4"
        strokeWidth="3"
      />
    </g>
  );
}

export default Edge;
