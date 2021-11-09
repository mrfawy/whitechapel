import React, { useState } from "react";

function Cross({ node, width, disabled }) {
  const center = width / 2;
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
        "cross",
        highlighted ? "highlighted" : "",
        node.disaled || disabled ? "disabled" : "",
      ].join(" ")}
      transform={`translate(${node.x},${node.y})`}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      <rect
        width={width}
        height={width}
        transform={`rotate(45,${center},${center})`}
      />
    </g>
  );
}

export default Cross;
