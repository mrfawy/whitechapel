import React, { useState } from "react";
import { scaleSequential } from "d3-scale";
import { interpolateViridis, interpolateReds } from "d3-scale-chromatic";

//const candidatePathColor = scaleSequential() .domain([1, 195]) .interpolator(interpolatePuRd);

const candidatePathColor = scaleSequential()
  .domain([1, 200])
  .range(["#ffffff", "#ff0000"])
  .interpolator(interpolateReds);

function Spot({ node, width, disabled = false }) {
  const [fill, setFill] = useState(candidatePathColor(+node.label));
  const [highlighted, setHighlighted] = useState(false);

  const onMouseEnter = (ev) => {
    setHighlighted(true);
  };
  const onMouseLeave = (ev) => {
    setHighlighted(false);
  };
  const onClick = (ev) => {
    if (!disabled) {
      alert(JSON.stringify(node));
    }
  };
  return (
    <g
      className={[
        "spot",
        highlighted ? "highlighted" : "",
        node.disaled || disabled ? "disabled" : "",
      ].join(" ")}
      transform={`translate(${node.x},${node.y})`}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      <circle cx={width / 2} cy={width / 2} r={width / 2} fill={fill} />
      <text
        x={width / 2}
        y={width / 2}
        dominantBaseline="middle"
        textAnchor="middle"
      >
        {node.label}
      </text>
    </g>
  );
}

export default Spot;
