import React from "react";
import Spot from "./Spot";
import Edge from "./Edge";
import Cross from "./Cross";

const spotWidth = 50;
const crossWidth = 20;
const nodes = [
  { id: "n1", label: "195", x: 100, y: 100, type: "spot" },
  { id: "n2", label: "20", x: 200, y: 300, type: "spot" },
  { id: "n3", label: "84", x: 300, y: 400, type: "spot" },

  { id: "c1", label: "195", x: 400, y: 500, type: "cross" },
  { id: "c2", label: "20", x: 500, y: 500, type: "cross" },
  { id: "c3", label: "84", x: 600, y: 500, type: "cross" },
];

const links = [
  { source: nodes[0], target: nodes[1] },
  { source: nodes[1], target: nodes[2] },

  { source: nodes[2], target: nodes[3] },
  { source: nodes[3], target: nodes[4] },
  { source: nodes[4], target: nodes[5] },
];
function Graph({ disabled }) {
  return (
    <g opacity={disabled ? ".5" : "1"}>
      {links.map((e) => {
        return (
          <Edge
            source={e.source}
            target={e.target}
            spotWidth={spotWidth}
            crossWidth={crossWidth}
          />
        );
      })}
      {nodes.map((n) => {
        if (n.type === "spot") {
          return (
            <Spot
              id={n.id}
              label={n.label}
              x={n.x}
              y={n.y}
              width={spotWidth}
              disabled={disabled}
            />
          );
        } else {
          return (
            <Cross
              id={n.id}
              x={n.x}
              y={n.y}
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
