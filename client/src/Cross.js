import React, { useState } from "react";

import { useSelector, useDispatch } from "react-redux";
import {
  onCrossClick,
  onCrossMouseEnter,
  onCrossMouseLeave,
} from "./fsm/OnCrossThunks";
function Cross({ node, width, disabled }) {
  const center = width / 2;
  const [highlighted, setHighlighted] = useState(false);
  const dispatch = useDispatch();
  const onMouseEnter = (ev) => {
    setHighlighted(true);
    dispatch(onCrossMouseEnter(node));
  };
  const onMouseLeave = (ev) => {
    setHighlighted(false);
    dispatch(onCrossMouseLeave(node));
  };
  const onClick = (ev) => {
    dispatch(onCrossClick(node));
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
