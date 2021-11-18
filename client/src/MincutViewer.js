import React from "react";
import { useSelector } from "react-redux";
import Spot from "./Spot";

function MincutViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.mincutEnabled);
  const graph = useSelector((state) => state.board.graph);
  const idToNode = (id) => graph.nodes.find((n) => n.id === id);
  const data = useSelector((state) => state.mincut.data);
  return (
    <g opacity={disabled ? "0" : "1"}>
      {data &&
        data.nodes.map((n) => {
          return (
            <Spot
              key={`nodes-spot-${n}`}
              node={idToNode(n)}
              width={spotWidth}
              className="cut-bridge"
            />
          );
        })}
      {data != null ? (
        <>
          <Spot
            key="mincut-source"
            node={idToNode(data.source)}
            width={spotWidth}
            className="cut-source"
          />
          <Spot
            key="mincut-target"
            node={idToNode(data.target)}
            width={spotWidth}
            className="cut-target"
          />
        </>
      ) : (
        ""
      )}
    </g>
  );
}

export default MincutViewer;
