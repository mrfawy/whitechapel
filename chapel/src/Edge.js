import React, { useState } from "react";

function Edge({ edge, spotWidth, crossWidth, disabled }) {
  const [highlighted, setHighlighted] = useState(false);

  const sourceCenter =
    edge.source.type === "spot" ? spotWidth / 2 : crossWidth / 2;
  const targetCenter =
    edge.target.type === "spot" ? spotWidth / 2 : crossWidth / 2;
  const onMouseEnter = (ev) => {
    setHighlighted(true);
  };
  const onMouseLeave = (ev) => {
    setHighlighted(false);
  };
  const onClick = (ev) => {
    if (!disabled) {
      alert(JSON.stringify(edge));
    }
  };
  return (
    <g
      className={[
        "edge",
        highlighted ? "highlighted" : "",
        edge.path ? "path" : "",
        edge.disaled || disabled ? "disabled" : "",
      ].join(" ")}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      <line
        className="background"
        x1={edge.source.x + sourceCenter}
        y1={edge.source.y + sourceCenter}
        x2={edge.target.x + targetCenter}
        y2={edge.target.y + targetCenter}
      />
      <line
        x1={edge.source.x + sourceCenter}
        y1={edge.source.y + sourceCenter}
        x2={edge.target.x + targetCenter}
        y2={edge.target.y + targetCenter}
      />
    </g>
  );
}

export default Edge;
