import React from "react";
import { useSelector, useDispatch } from "react-redux";
import Move from "./Move";

function MoveLegend() {
  const gameState = useSelector((state) => state.game.gameState);
  const moves = gameState ? gameState.night.current.moves : null;
  return (
    <div className="moveLegend">
      {moves &&
        moves.map((move, i) => {
          return <Move key={`move-${i}`} move={move} />;
        })}
    </div>
  );
}

export default MoveLegend;
