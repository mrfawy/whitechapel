import React from "react";
import { useSelector, useDispatch } from "react-redux";
import { onEdgeClick } from "./fsm/OnEdgeThunks";

const calcLines = (edge, sourceCenter, targetCenter) => {
  const lines = [];
  if (edge.points && edge.points.length > 0) {
    //first leg
    lines.push({
      x1: edge.source.x + sourceCenter,
      y1: edge.source.y + sourceCenter,
      x2: edge.points[0].x,
      y2: edge.points[0].y,
    });
    for (let i = 0; i < edge.points.length - 1; i++) {
      lines.push({
        x1: edge.points[i].x,
        y1: edge.points[i].y,
        x2: edge.points[i + 1].x,
        y2: edge.points[i + 1].y,
      });
    }

    //last leg
    lines.push({
      x1: edge.points[edge.points.length - 1].x,
      y1: edge.points[edge.points.length - 1].y,
      x2: edge.target.x + targetCenter,
      y2: edge.target.y + targetCenter,
    });
  } else {
    lines.push({
      x1: edge.source.x + sourceCenter,
      y1: edge.source.y + sourceCenter,
      x2: edge.target.x + targetCenter,
      y2: edge.target.y + targetCenter,
    });
    //intermediate path points exists
  }
  return lines;
};
function Edge({ edge, spotWidth, crossWidth, disabled }) {
  const isMatchingEnd = (end) => {
    return end === edge.source.id || end === edge.target.id;
  };
  const isMatchingEdge = (e) => {
    return isMatchingEnd(e[0]) && isMatchingEnd(e[1]);
  };
  const highlightedEdges = useSelector(
    (state) => state.game.gameState.highlightedEdges
  );
  const highlighted =
    highlightedEdges != null && highlightedEdges.some(isMatchingEdge);
  const dispatch = useDispatch();
  const sourceCenter =
    edge.source.type === "spot" ? spotWidth / 2 : crossWidth / 2;
  const targetCenter =
    edge.target.type === "spot" ? spotWidth / 2 : crossWidth / 2;
  const onMouseEnter = (ev) => {};
  const onMouseLeave = (ev) => {};
  const onClick = (ev) => {
    dispatch(onEdgeClick(edge));
  };
  return (
    <g
      className={[
        "edge",
        highlighted ? "highlighted" : "",
        edge.path ? "path" : "",
        edge.disaled || disabled ? "disabled" : "",
      ].join(" ")}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
    >
      {calcLines(edge, sourceCenter, targetCenter).map((l, i) => {
        return (
          <>
            <line
              key={`edge-line-bgnd-${i}`}
              className="background"
              x1={l.x1}
              y1={l.y1}
              x2={l.x2}
              y2={l.y2}
            />
            <line
              key={`edge-line-${i}`}
              x1={l.x1}
              y1={l.y1}
              x2={l.x2}
              y2={l.y2}
            />
          </>
        );
      })}
    </g>
  );
}

export default Edge;
