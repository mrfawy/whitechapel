import React from "react";
import { scaleSequential } from "d3-scale";
import {
  interpolateViridis,
  interpolateReds,
  interpolatePuRd,
} from "d3-scale-chromatic";
import { scaleOrdinal } from "d3-scale";
const shadowOffset = 10;

const hover = (ev) => console.log("hovered over:" + ev);
//const candidatePathColor = scaleSequential() .domain([1, 195]) .interpolator(interpolatePuRd);

const candidatePathColor = scaleSequential()
  .domain([1, 100])
  .range(["#BD2D28", "#712422"]);
function Spot({
  id,
  label,
  x,
  y,
  width,
  disabled,
  highlighted,
  highlightColor = "#00ff00",
}) {
  return (
    <g
      key={id}
      transform={`translate(${x},${y})`}
      onClick={!disabled ? (ev) => alert("hi") : ""}
      onMouseEnter={hover}
    >
      <circle
        cx={width / 2}
        cy={width / 2}
        r={width / 2}
        fill={candidatePathColor(+label)}
        filter={
          highlighted
            ? `drop-shadow(0px 0px ${shadowOffset}px ${highlightColor})`
            : ""
        }
      />
      <text
        x={width / 2}
        y={width / 2}
        dominantBaseline="middle"
        textAnchor="middle"
      >
        {label}
      </text>
    </g>
  );
}

export default Spot;
