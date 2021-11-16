import React from "react";
import { useSelector } from "react-redux";
import Spot from "./Spot";

function AlleyViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.alleyEnabled);
  const graph = useSelector((state) => state.board.graph);
  const alley = useSelector((state) => state.alley.data);
  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {alley &&
        alley.alley.map((n) => {
          return (
            <Spot
              key={`alley-${n}`}
              node={idToNode(n)}
              width={spotWidth}
              fill="#0000ff"
            />
          );
        })}
      {alley &&
        alley.source.map((n) => {
          return (
            <Spot
              key={`alley-${n}`}
              node={idToNode(n)}
              width={spotWidth}
              fill="#ff00ff"
            />
          );
        })}
    </g>
  );
}

export default AlleyViewer;
