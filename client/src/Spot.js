import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import {
  onSpotClick,
  onSpotClick_ctrl,
  onSpotMouseEnter,
  onSpotMouseLeave,
} from "./fsm/OnSpotThunks";

const getSearches = (id, gameState) => {
  if (gameState != null && id in gameState.night.current.searches) {
    return gameState.night.current.searches[id].join(", ");
  } else return "";
};
function Spot({ node, width, imgUrl = null, className = "", fill = null }) {
  const highlightedSpots = useSelector(
    (state) => state.game.gameState.highlightedSpots
  );
  const highlighted =
    highlightedSpots != null && highlightedSpots.includes(node.id);
  const gameState = useSelector((state) => state.game.gameState);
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
        className,
        highlighted ? "highlighted" : "",
        node.marked ? "marked" : "",
      ].join(" ")}
      transform={`translate(${node.x},${node.y})`}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      {fill != null ? (
        <circle
          cx={width / 2}
          cy={width / 2}
          r={width / 2}
          style={{ fill: fill }}
        />
      ) : (
        <circle cx={width / 2} cy={width / 2} r={width / 2} />
      )}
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
      <title>{getSearches(node.id, gameState)}</title>
    </g>
  );
}

export default Spot;
