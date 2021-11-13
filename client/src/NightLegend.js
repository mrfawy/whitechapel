import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import { advanceNight } from "./features/gameSlice";
import night from "./images/night.jpg";
const width = 50;
const margin = { top: 2 };

function NightLegend() {
  const dispatch = useDispatch();
  const gameState = useSelector((state) => state.game.gameState);
  const onClick = () => {
    console.log("incrementing");
    dispatch(advanceNight());
  };

  return (
    <div className="nightLegend">
      {gameState && gameState.night.current ? (
        <svg width={width}>
          <g onClick={onClick}>
            <circle cx={width / 2} cy={width / 2} r={width / 2 - margin.top} />
            <image width={width} height={width} href={night}>
              <title>#Kills: {gameState.night.current.killsLeft}</title>
            </image>
            <text x={width / 2} y={width / 2}>
              {gameState.night.current.id}
            </text>
          </g>
        </svg>
      ) : (
        ""
      )}
    </div>
  );
}
export default NightLegend;
