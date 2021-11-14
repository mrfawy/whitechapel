import React from "react";
import policeHelmet from "./images/police-helmet.png";
import { useSelector, useDispatch } from "react-redux";
const width = 50;
const margin = 2;

const getImg = () => policeHelmet;

function Police({ police, disabled = false }) {
  return (
    <div className="police">
      <svg width={width} height={width}>
        <g>
          <circle
            cx={width / 2}
            cy={width / 2}
            r={width / 2 - margin}
            style={{ fill: police, opacity: 0.9 }}
          />
          <image
            width={width - margin}
            height={width - margin}
            href={getImg()}
          />
          <text x={width / 2} y={width / 2}></text>
        </g>
      </svg>
    </div>
  );
}

export default Police;
