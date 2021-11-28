import React from "react";

import { useDispatch } from "react-redux";
import { onButtonClick } from "./fsm/OnButtonThunks";

function Button({
  id,
  label,
  imgUrl,
  tooltip = "",
  payload = null,
  className = "",
  fill = "",
  onClick = null,
  width = 40,
  disabled = false,
}) {
  const dispatch = useDispatch();
  const handle = () => {
    onClick != null ? onClick() : dispatch(onButtonClick({ id, payload }));
  };
  return (
    <div
      className={["button", className, disabled ? "disabled" : ""].join(" ")}
      onClick={handle}
      onTouchStart={handle}
    >
      <svg width={width} height={width}>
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
          <title>{tooltip}</title>
        </g>
      </svg>
    </div>
  );
}

export default Button;
