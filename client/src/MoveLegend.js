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
  normal: null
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
  const offset = 72;
  const width = 33;
  const legendX = 347;
  const legnedY = 1354;
  return (
    <g transform={`translate(${legendX},${legnedY})`}>
      {moves &&
        moves.map((move, i) => (
          <g
            className={["move", i <= 4 ? "roman" : ""].join(" ")}
            transform={`translate(${i * offset})`}
            onClick={() => onMoveClick("btn-move", move)}
          >
            <circle cx={width / 2} cy={width / 2} r={width / 2} />
			{getImg(move.type, move.hasJack)!=null ?
			(
				<image
				  width={width}
				  height={width}
				  href={getImg(move.type, move.hasJack)}
				/>) :<></>
			}
            <text x={width / 2} y={width / 2}>
              {move.id}
            </text>
          </g>
        ))}
    </g>
  );
}
export default MoveLegend;
