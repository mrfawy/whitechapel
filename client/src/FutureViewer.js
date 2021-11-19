import React from "react";
import { scaleSequential } from "d3-scale";
import { useSelector, useDispatch } from "react-redux";
import { interpolatePlasma } from "d3-scale-chromatic";
import Spot from "./Spot";

const calcColorRange = (futureList, idx) => {
  if (futureList != null) {
    const future = futureList[idx];

    if (future && future.length > 0) {
      const max = future[0].score;
      const min = future[future.length - 1].score;
      return scaleSequential()
        .domain([min, max])
        .interpolator(interpolatePlasma);
    }
  }
};

function FutureViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.futureEnabled);
  const graph = useSelector((state) => state.board.graph);
  const futureList = useSelector((state) => state.future.futureList);
  const currentFutureIdx = useSelector(
    (state) => state.future.currentFutureIdx
  );

  const dispatch = useDispatch();

  const colorRange = calcColorRange(futureList, currentFutureIdx);
  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {futureList &&
        futureList[currentFutureIdx].map((f, i) => {
          return (
            <Spot
              key={`future-${f.node}`}
              node={idToNode(f.node)}
              width={spotWidth}
              fill={colorRange(+f.score)}
            />
          );
        })}
    </g>
  );
}

export default FutureViewer;
