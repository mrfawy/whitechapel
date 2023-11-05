import React from "react";
import { useSelector } from "react-redux";
import Spot from "./Spot";

const clueScale = 1.2;
function ClueViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.clueEnabled);
  const gameState = useSelector((state) => state.game.gameState);
  const graph = useSelector((state) => state.board.graph);

  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {gameState &&
        gameState.night.current.clues.map((n) => {
          return (
            <Spot
              key={`clue-${n}`}
              node={idToNode(n)}
              width={spotWidth * clueScale}
              className="clue"
            />
          );
        })}
      {gameState &&
        gameState.night.current.kills.map((n) => {
          return (
            <Spot
              key={`kill-${n}`}
              node={idToNode(n)}
              width={spotWidth * clueScale}
              className="kill"
            />
          );
        })}
    </g>
  );
}

export default ClueViewer;
