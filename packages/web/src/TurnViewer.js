import React from "react";
import { useSelector } from "react-redux";
import Button from "./Button";
import policeImg from "./images/police-turn.png";
import jackImg from "./images/jack-ripper.png";

const width = 50;
function TurnViewer() {
  const gameState = useSelector((state) => state.game.gameState);
  const turn = gameState != null ? gameState.turn : null;
  const isJackTurn = gameState != null ? gameState.turn === "jack" : false;
  const policeColorMap =
    gameState != null ? gameState.night.current.policeColorMap : {};
  return (
    <div className="turn-viewer">
      {isJackTurn ? (
        <Button
          id="btn-jack"
          payload=""
          label=""
          imgUrl={jackImg}
          width={width}
          tooltip="Jack turn "
        />
      ) : (
        <Button
          id="btn-police"
          payload={turn}
          label=""
          fill={policeColorMap[turn]}
          imgUrl={policeImg}
          width={width}
          tooltip="Police turn "
        />
      )}
    </div>
  );
}

export default TurnViewer;
