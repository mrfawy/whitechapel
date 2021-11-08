import React from "react";

const shadowOffset = 10;
const shadowColor = "#00ff00";

const hover = (ev) => console.log("hovered over:" + ev);

function Spot({ id, label, x, y, width, disabled }) {
  return (
    <g
      transform={`translate(${x},${y})`}
      onClick={!disabled ? (ev) => alert("hi") : ""}
      onMouseEnter={hover}
    >
      <circle
        cx={width / 2}
        cy={width / 2}
        r={width / 2}
        fill="blue"
        filter={`drop-shadow(0px 0px ${shadowOffset}px ${shadowColor})`}
      />
      <text
        x={width / 2}
        y={width / 2}
        dominant-baseline="middle"
        text-anchor="middle"
      >
        {label}
      </text>
    </g>
  );
}

export default Spot;
