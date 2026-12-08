import React from "react";
import { useSelector } from "react-redux";
import Spot from "./Spot";
import policeHelmet from "./images/police-helmet.png";

function PoliceViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.policeEnabled);

  const graph = useSelector((state) => state.board.graph);
  const game = useSelector((state) => state.game.gameState);
  const policePositions = game ? game.night.current.police : null;
  const policeColorMap = game != null ? game.night.current.policeColorMap : {};
  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {policePositions &&
        policePositions.map((policePos, i) => {
          return policePos.node !== "" ? (
            <Spot
              key={`police-${i}`}
              node={idToNode(policePos.node)}
              width={spotWidth}
              imgUrl={policeHelmet}
              fill={policeColorMap[policePos.id]}
            />
          ) : (
            <></>
          );
        })}
    </g>
  );
}

export default PoliceViewer;
