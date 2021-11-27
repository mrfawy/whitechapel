import React from "react";
import { useSelector } from "react-redux";
import Spot from "./Spot";

function HideoutViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.hideoutEnabled);
  const hideouts = useSelector((state) => state.game.gameState.hideouts);

  const graph = useSelector((state) => state.board.graph);
  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {!disabled &&
        hideouts &&
        hideouts.map((n) => {
          return (
            <Spot
              key={`hideout-${n}`}
              node={idToNode(n)}
              width={spotWidth}
              className="hideout"
            />
          );
        })}
    </g>
  );
}

export default HideoutViewer;
