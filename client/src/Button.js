import React from "react";

import { useSelector, useDispatch } from "react-redux";
import { onButtonClick } from "./fsm/OnButtonThunks";

const margin = 5;

function Button({
  id,
  label,
  imgUrl,
  payload = null,
  className = "",
  fill = "",
  onClick = null,
  width = 50,
  disabled = false,
}) {
  const dispatch = useDispatch();
  return (
    <div
      className={["button", className, disabled ? "disabled" : ""].join(" ")}
      onClick={
        onClick != null
          ? onClick
          : (ev) => dispatch(onButtonClick({ id, payload }))
      }
    >
      <svg width={width + margin} height={width + margin}>
        <g>
          <circle
            cx={width / 2}
            cy={width / 2}
            r={width / 2}
            style={{ fill: fill }}
          />
          <image width={width} height={width} href={imgUrl ? imgUrl : ""} />
          <text x={width / 2} y={width / 2}>
            {label}
          </text>
        </g>
      </svg>
    </div>
  );
}

export default Button;
