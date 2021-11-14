import React, { useState, useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import Spot from "./Spot";
import policeHelmet from "./images/police-helmet.png";

function PoliceViewer({ spotWidth }) {
  const disabled = !useSelector((state) => state.overlay.policeEnabled);

  const graph = useSelector((state) => state.board.graph);
  const game = useSelector((state) => state.game.gameState);
  const policePositions = game ? game.night.current.police.positions : null;

  const idToNode = (id) => graph.nodes.find((n) => n.id === id);

  console.log(policePositions);

  return (
    <g opacity={disabled ? "0" : "1"}>
      {policePositions &&
        policePositions.map((policePos) => {
          return policePos.node != "" ? (
            <Spot
              key={`police-${policePos.id}`}
              node={idToNode(policePos.node)}
              width={spotWidth}
              imgUrl={policeHelmet}
              fill={policePos.id}
              disabled={disabled}
            />
          ) : (
            <></>
          );
        })}
    </g>
  );
}

export default PoliceViewer;
