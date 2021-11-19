import React, { useEffect } from "react";
import { useSelector } from "react-redux";
import Button from "./Button";
import policeImg from "./images/police-turn.png";
import jackImg from "./images/jack-ripper.png";

const width = 50;
function TurnViewer() {
  const gameState = useSelector((state) => state.game.gameState);
  const isJackTurn = useSelector((state) => state.game.isJackTurn);
  useEffect(() => {}, [gameState, isJackTurn]);
  const currentPoliceIdx = useSelector((state) => state.game.currentPoliceIdx);
  const policeHead =
    gameState != null ? gameState.night.current.police[0].id : null;
  const currentPolice =
    gameState != null && currentPoliceIdx != null
      ? gameState.night.current.police[currentPoliceIdx].id
      : null;
  return (
    <div className="turn-viewer">
      {isJackTurn ? (
        <Button
          id="btn-jack"
          payload=""
          label=""
          imgUrl={jackImg}
          width={width}
        />
      ) : (
        <Button
          id="btn-police"
          payload={currentPolice}
          label={currentPolice === policeHead ? "*" : ""}
          fill={currentPolice}
          imgUrl={policeImg}
          width={width}
        />
      )}
    </div>
  );
}

export default TurnViewer;
