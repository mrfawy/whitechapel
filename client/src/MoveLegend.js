import React from "react";
import { useSelector } from "react-redux";
import moveAlley from "./images/move-alley.png";
import moveCoach from "./images/move-coach.png";
import moveJack from "./images/move-jack.png";
import moveStart from "./images/move-start.png";
import { useDispatch } from "react-redux";
import { onButtonClick } from "./fsm/OnButtonThunks";

const imageMap = {
  alley: moveAlley,
  coach: moveCoach,
  start: moveStart,
  normal: null,
};
const getImg = (moveType, hasJack) => (hasJack ? moveJack : imageMap[moveType]);

function MoveLegend() {
  const dispatch = useDispatch();
  const onMoveClick = (id, payload) => {
    console.log("move click here");
    dispatch(onButtonClick({ id, payload }));
  };
  const gameState = useSelector((state) => state.game.gameState);
  const blankMoves = [
    "V",
    "IV",
    "III",
    "II",
    "I",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "13",
    "14",
    "15",
  ];
  const jackMove = gameState ? gameState.night.current.jackMove : null;
  const offset = 72;
  const width = 33;
  const legendX = 347;
  const legnedY = 1354;
  return (
    <g transform={`translate(${legendX},${legnedY})`}>
      {jackMove &&
        blankMoves.map((move, i) => (
          <g
            className={["move", i <= 4 ? "roman" : ""].join(" ")}
            transform={`translate(${i * offset})`}
            onClick={() => onMoveClick("btn-move", move)}
          >
            <circle cx={width / 2} cy={width / 2} r={width / 2} />
            {getImg(move.type, i == jackMove) != null ? (
              <image
                width={width}
                height={width}
                href={getImg(move.type, i == jackMove)}
              />
            ) : (
              <></>
            )}
            <text x={width / 2} y={width / 2}>
              {blankMoves[i]}
            </text>
          </g>
        ))}
    </g>
  );
}
export default MoveLegend;
