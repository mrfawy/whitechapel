import React, { useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import Spot from "./Spot";

function ClueViewer({ spotWidth, disabled }) {
  const gameState = useSelector((state) => state.game.gameState);
  const graph = useSelector((state) => state.board.graph);

  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {gameState &&
        gameState.night.clues.map((n) => {
          return (
            <Spot
              key={`clue-${n}`}
              node={idToNode(n)}
              isClue={true}
              width={spotWidth}
              disabled={disabled}
            />
          );
        })}
      {gameState &&
        gameState.night.kills.map((n) => {
          return (
            <Spot
              key={`kill-${n}`}
              node={idToNode(n)}
              isKill={true}
              width={spotWidth}
              disabled={disabled}
            />
          );
        })}
    </g>
  );
}

export default ClueViewer;
