import React from "react";
import { useSelector, useDispatch } from "react-redux";
import Edge from "./Edge";

function PathViewer({ spotWidth, crossWidth, disabled }) {
  const board = useSelector((state) => state.board.graph);
  const paths = useSelector((state) => state.path.paths);
  const currentPathIdx = useSelector((state) => state.path.currentPathIdx);
  return (
    <g opacity={disabled ? ".5" : "1"}>
      {paths &&
        paths[currentPathIdx].map((e, i) => {
          return (
            <Edge
              key={`path-${i}`}
              edge={{
                source: board.nodes.find((n) => n.id === e.source),
                target: board.nodes.find((n) => n.id === e.target),
                path: true,
              }}
              spotWidth={spotWidth}
              crossWidth={crossWidth}
              disabled={disabled}
            />
          );
        })}
    </g>
  );
}

export default PathViewer;
