import React from "react";
import "./images/move-alley.jpg";
import moveAlley from "./images/move-alley.jpg";
import moveCoach from "./images/move-coach.jpg";
import moveJack from "./images/move-jack.png";
import moveNormal from "./images/move-normal.jpg";
import moveStart from "./images/move-start.png";
import { useSelector, useDispatch } from "react-redux";
import { onMoveClick } from "./fsm/onMoveThunks";
const width = 50;
const margin = 5;

const imageMap = {
  alley: moveAlley,
  coach: moveCoach,
  start: moveStart,
  normal: moveNormal,
};
const getImg = (moveType, hasJack) => (hasJack ? moveJack : imageMap[moveType]);

function Move({ move, onClick = null, disabled = false }) {
  const dispatch = useDispatch();
  const onMove = (ev) => {
    dispatch(onMoveClick(move));
  };
  return (
    <div
      className={["move", disabled ? "disabled" : ""].join(" ")}
      onClick={onClick != null ? onClick : onMove}
    >
      <svg width={width + margin} height={width + margin}>
        <g>
          <circle cx={width / 2} cy={width / 2} r={width / 2} />
          <image
            width={width}
            height={width}
            href={getImg(move.type, move.hasJack)}
          />
          <text x={width / 2} y={width / 2}>
            {move.id}
          </text>
        </g>
      </svg>
    </div>
  );
}

export default Move;
