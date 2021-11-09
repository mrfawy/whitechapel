import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import { actions } from "../../features/night";
import blood from "./blood.jpg";
const width = 50;
const margin = { top: 2 };

function NightLegend() {
  const dispatch = useDispatch();
  const night = useSelector((state) => state.night.value);
  const onClick = () => {
    console.log("incrementing");
    dispatch(actions.incrementNight());
  };
  return (
    <div className="night">
      <svg width={width}>
        <g onClick={onClick}>
          <circle
            cx={width / 2}
            cy={width / 2}
            fill="none"
            stroke="black"
            strokeWidth="2"
            r={width / 2 - margin.top}
          />
          <image
            href={blood}
            width={width}
            height={width}
            stroke="black"
            strokeWidth="2"
            clipPath="circle(40%)"
          >
            <title>#Kills: {night.numKills}</title>
          </image>
          <text x={width / 2} y={width / 2}>
            {night.label}
          </text>
        </g>
      </svg>
    </div>
  );
}
export default NightLegend;
