import React, { useState, useEffect } from "react";
import { scaleSequential } from "d3-scale";
import { useSelector, useDispatch } from "react-redux";
import { interpolateViridis, interpolateYlOrRd } from "d3-scale-chromatic";
import Spot from "./Spot";
import Cross from "./Cross";
import Edge from "./Edge";
import { getCandidate } from "./features/candidateSlice";

function MincutViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.mincutEnabled);
  const graph = useSelector((state) => state.board.graph);
  const idToNode = (id) => graph.nodes.find((n) => n.id === id);
  const data = useSelector((state) => state.mincut.data);
  console.log(data);
  return (
    <g opacity={disabled ? "0" : "1"}>
      {data &&
        data.nodes.map((n) => {
          return (
            <Spot
              key={`nodes-spot-${n}`}
              node={idToNode(n)}
              width={spotWidth}
              fill="purple"
            />
          );
        })}
      {data != null ? (
        <>
          <Spot
            key="mincut-source"
            node={idToNode(data.source)}
            width={spotWidth}
            fill="green"
          />
          <Spot
            key="mincut-target"
            node={idToNode(data.target)}
            width={spotWidth}
            fill="orange"
          />
        </>
      ) : (
        ""
      )}
    </g>
  );
}

export default MincutViewer;
