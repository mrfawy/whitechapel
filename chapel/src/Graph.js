import React, { useEffect, useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import Spot from "./Spot";
import Edge from "./Edge";
import Cross from "./Cross";
import { getGraph } from "./features/boardSlice";

const spotWidth = 50;
const crossWidth = 20;
function Graph({ disabled }) {
  const dispatch = useDispatch();
  const board = useSelector((state) => state.board.graph);
  useEffect(() => {
    dispatch(getGraph());
  }, [dispatch]);

  if (!board) return "loading";
  else
    return (
      <g opacity={disabled ? ".5" : "1"}>
        {board.links.map((e, i) => {
          return (
            <Edge
              key={`edge-${i}`}
              edge={{
                source: board.nodes.find((n) => n.id === e.source),
                target: board.nodes.find((n) => n.id === e.target),
                disabled: false,
              }}
              spotWidth={spotWidth}
              crossWidth={crossWidth}
              disabled={disabled}
            />
          );
        })}
        {board.path.map((e, i) => {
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
        {board.nodes.map((n) => {
          if (n.type === "spot") {
            return (
              <Spot key={n.id} node={n} width={spotWidth} disabled={disabled} />
            );
          } else {
            return (
              <Cross
                key={n.id}
                node={n}
                width={crossWidth}
                disabled={disabled}
              />
            );
          }
        })}
      </g>
    );
}
export default Graph;
