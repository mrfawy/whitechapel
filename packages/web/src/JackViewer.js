import React from "react";
import { useSelector } from "react-redux";
import Spot from "./Spot";
import moveJack from "./images/move-jack.png";
function JackViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.jackEnabled);
  const graph = useSelector((state) => state.board.graph);
  const game = useSelector((state) => state.game.gameState);
  const jackLoc = game ? game.night.current.jackLoc : null;

  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      <Spot
        key={`jack-loc`}
        node={idToNode(jackLoc)}
        width={spotWidth}
        imgUrl={moveJack}
        fill="white"
      />
    </g>
  );
}

export default JackViewer;
