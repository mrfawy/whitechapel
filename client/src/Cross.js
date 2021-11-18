import React, { useState } from "react";

import { useSelector, useDispatch } from "react-redux";
import {
  onCrossClick,
  onCrossMouseEnter,
  onCrossMouseLeave,
} from "./fsm/OnCrossThunks";
function Cross({ node, width, disabled }) {
  const center = width / 2;
  const highlightedCrossings = useSelector(
    (state) => state.game.highlightedCrossings
  );
  const highlighted =
    highlightedCrossings != null && highlightedCrossings.includes(node.id);
  const dispatch = useDispatch();
  const onMouseEnter = (ev) => {
    dispatch(onCrossMouseEnter(node));
  };
  const onMouseLeave = (ev) => {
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
