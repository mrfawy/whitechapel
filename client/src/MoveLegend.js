import React from "react";
import { useSelector, useDispatch } from "react-redux";
import moveAlley from "./images/move-alley.jpg";
import moveCoach from "./images/move-coach.jpg";
import moveJack from "./images/move-jack.png";
import moveNormal from "./images/move-normal.jpg";
import moveStart from "./images/move-start.png";
import Button from "./Button";
const imageMap = {
  alley: moveAlley,
  coach: moveCoach,
  start: moveStart,
  normal: moveNormal,
};
const getImg = (moveType, hasJack) => (hasJack ? moveJack : imageMap[moveType]);

function MoveLegend() {
  const gameState = useSelector((state) => state.game.gameState);
  const moves = gameState ? gameState.night.current.moves : null;
  return (
    <div className="moveLegend">
      {moves &&
        moves.map((move, i) => {
          return (
            <Button
              key={`btn-move-${i}`}
              id={`btn-move-${i}`}
              label={move.id}
              payload={move}
              imgUrl={getImg(move.type, move.hasJack)}
            />
          );
        })}
    </div>
  );
}

export default MoveLegend;
