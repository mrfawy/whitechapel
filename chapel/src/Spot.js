import React, { useState } from "react";
import { scaleSequential } from "d3-scale";
import {
  interpolateViridis,
  interpolateReds,
  interpolatePuRd,
} from "d3-scale-chromatic";
import { scaleOrdinal } from "d3-scale";
const shadowOffset = 10;

//const candidatePathColor = scaleSequential() .domain([1, 195]) .interpolator(interpolatePuRd);

const candidatePathColor = scaleSequential()
  .domain([1, 100])
  .range(["#BD2D28", "#712422"]);
const highlightColor = "#00ff00";
function Spot({ id, label, x, y, width, disabled = false }) {
  const [fill, setFill] = useState(candidatePathColor(+label));
  const [highlighted, setHighlighted] = useState(false);

  const onMouseEnter = (ev) => {
    setFill("blue");
    setHighlighted(true);
  };
  const onMouseLeave = (ev) => {
    setFill(candidatePathColor(+label));
    setHighlighted(false);
  };
  const onClick = (ev) => {
    if (!disabled) {
      alert("hi");
    }
  };
  return (
    <g
      key={id}
      transform={`translate(${x},${y})`}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      <circle
        cx={width / 2}
        cy={width / 2}
        r={width / 2}
        fill={fill}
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
