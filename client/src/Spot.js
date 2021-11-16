import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import { setHighlightedSpots } from "./features/gameSlice";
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
  disabled = false,
  imgUrl = null,
  fill = "#404040",
}) {
  const [hover, sethover] = useState(false);
  const highlightedSpots = useSelector((state) => state.game.highlightedSpots);
  const highlighted = highlightedSpots != null && node.id in highlightedSpots;
  const dispatch = useDispatch();
  const onMouseEnter = (ev) => {
    console.log(node);
    console.log(disabled);
    sethover(true);
    dispatch(onSpotMouseEnter(node));
  };
  const onMouseLeave = (ev) => {
    sethover(false);
    dispatch(onSpotMouseLeave(node));
  };
  const onClick = (ev) => {
    ev.ctrlKey ? dispatch(onSpotClick_ctrl(node)) : dispatch(onSpotClick(node));
  };
  return (
    <g
      className={[
        "spot",
        highlighted || hover ? "highlighted" : "",
        isClue ? "clue" : "",
        isKill ? "kill" : "",
        disabled ? "disabled" : "",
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
