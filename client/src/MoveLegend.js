import React from "react";
import { useSelector } from "react-redux";
import moveAlley from "./images/move-alley.jpg";
import moveCoach from "./images/move-coach.jpg";
import moveJack from "./images/move-jack.png";
import moveNormal from "./images/move-normal.jpg";
import moveStart from "./images/move-start.png";
import { useDispatch } from "react-redux";
import { onButtonClick } from "./fsm/OnButtonThunks";

const imageMap = {
  alley: moveAlley,
  coach: moveCoach,
  start: moveStart,
  normal: moveNormal,
};
const getImg = (moveType, hasJack) => (hasJack ? moveJack : imageMap[moveType]);

function MoveLegend() {
  const dispatch = useDispatch();
  const onMoveClick = (id, payload) => {
    console.log("move click here");
    dispatch(onButtonClick({ id, payload }));
  };
  const gameState = useSelector((state) => state.game.gameState);
  const moves = gameState ? gameState.night.current.moves : null;
  const offset = 71;
  const width = 40;
  const legendX = 350;
  const legnedY = 1340;
  return (
    <g transform={`translate(${legendX},${legnedY})`}>
      {moves &&
        moves.map((move, i) => (
          <g
            className="button"
            transform={`translate(${i * offset})`}
            onClick={() => onMoveClick("btn-move", move)}
          >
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
        ))}
    </g>
  );
}
export default MoveLegend;
