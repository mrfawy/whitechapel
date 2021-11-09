import React, { useEffect, useState } from "react";
import Spot from "./Spot";
import Edge from "./Edge";
import Cross from "./Cross";

const spotWidth = 50;
const crossWidth = 20;
function Graph({ disabled }) {
  const [board, setBoard] = useState(null);
  useEffect(() => {
    const fetchData = async () => {
      const response = await fetch("http://10.8.3.3:5000/board");
      const newData = await response.json();
      setBoard(newData);
    };
    fetchData();
  }, []);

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
