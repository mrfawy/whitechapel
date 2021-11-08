import React from "react";

function Cross({ id, x, y, width, disabled }) {
  const center = width / 2;
  return (
    <g key={id} transform={`translate(${x},${y})`}>
      <rect
        width={width}
        height={width}
        transform={`rotate(45,${center},${center})`}
        filter="drop-shadow( 0px 0px 10px #ffff00"
      />{" "}
    </g>
  );
}

export default Cross;
