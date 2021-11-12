import React, { useState } from "react";
function Spot({
  node,
  width,
  isClue = false,
  isKill = false,
  disabled = false,
  fill = "#0d6efd",
}) {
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
        isClue ? "clue" : "",
        isKill ? "kill" : "",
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
