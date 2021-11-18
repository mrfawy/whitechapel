import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import {
  onSpotClick,
  onSpotClick_ctrl,
  onSpotMouseEnter,
  onSpotMouseLeave,
} from "./fsm/OnSpotThunks";
function Spot({
  node,
  width,
  isClue = false,
  isKill = false,
  imgUrl = null,
  fill = "#ffffff",
}) {
  const highlightedSpots = useSelector((state) => state.game.highlightedSpots);
  const highlighted =
    highlightedSpots != null && highlightedSpots.includes(node.id);
  const dispatch = useDispatch();
  const onMouseEnter = (ev) => {
    dispatch(onSpotMouseEnter(node));
  };
  const onMouseLeave = (ev) => {
    dispatch(onSpotMouseLeave(node));
  };
  const onClick = (ev) => {
    ev.ctrlKey ? dispatch(onSpotClick_ctrl(node)) : dispatch(onSpotClick(node));
  };
  return (
    <g
      className={[
        "spot",
        highlighted ? "highlighted" : "",
        isClue ? "clue" : "",
        isKill ? "kill" : "",
      ].join(" ")}
      transform={`translate(${node.x},${node.y})`}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      <circle cx={width / 2} cy={width / 2} r={width / 2} fill={fill} />
      {imgUrl != null ? (
        <image width={width} height={width} href={imgUrl} />
      ) : (
        <></>
      )}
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
