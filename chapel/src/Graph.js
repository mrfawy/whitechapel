import React, { useEffect, useState } from "react";
import Spot from "./Spot";
import Edge from "./Edge";
import Cross from "./Cross";

const spotWidth = 50;
const crossWidth = 20;
// const nodes = [
//   { id: "n1", label: "195", x: 100, y: 100, type: "spot" },
//   { id: "n2", label: "10", x: 200, y: 300, type: "spot" },
//   { id: "n3", label: "100", x: 300, y: 400, type: "spot" },

//   { id: "c1", label: "195", x: 400, y: 500, type: "cross" },
//   { id: "c2", label: "20", x: 500, y: 500, type: "cross" },
//   { id: "c3", label: "84", x: 600, y: 500, type: "cross" },
// ];

// const links = [
//   { source: "n1", target: "n2" },
//   { source: "n2", target: "n3" },

//   { source: "n3", target: "c1" },
//   { source: "c1", target: "c2" },
//   { source: "c2", target: "c3" },
// ];
function Graph({ disabled }) {
  const [board, setBoard] = useState(null);
  useEffect(() => {
    const fetchData = async () => {
      const response = await fetch("http://10.8.1.5:5000/board");
      const newData = await response.json();
      console.log("loaded board");
      console.log(newData);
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
              id={i}
              source={board.nodes.find((n) => n.id === e.source)}
              target={board.nodes.find((n) => n.id === e.target)}
              spotWidth={spotWidth}
              crossWidth={crossWidth}
            />
          );
        })}
        {board.nodes.map((n) => {
          if (n.type === "spot") {
            return (
              <Spot
                id={n.id}
                label={n.label}
                x={n.x}
                y={n.y}
                width={spotWidth}
                disabled={disabled}
                highlighted={true}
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
