import React, { useEffect } from "react";
import { useSelector } from "react-redux";
import Button from "./Button";
import moveAlleyImg from "./images/move-alley.png";
import moveCoachImg from "./images/move-coach.png";
import moveNormalImg from "./images/move-normal.png";
import nightImg from "./images/night.png";
import policeImg from "./images/police-helmet.png";
import jackImg from "./images/jack-ripper.png";

function NightLegend() {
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
  const normalMovesLeft =
    gameState != null && gameState.night.current.moves.some((e) => e.hasJack)
      ? gameState.night.current.moves.length -
        gameState.night.current.moves.findIndex((e) => e.hasJack) -
        1
      : "";
  return (
    <>
      {console.log(gameState) && gameState !== null ? (
        <>
          <Button
            id="btn-night"
            payload={gameState.night.current}
            label={gameState.night.current.id}
            imgUrl={nightImg}
          />
          {isJackTurn ? (
            <Button id="btn-jack" payload="" label="" imgUrl={jackImg} />
          ) : (
            <Button
              id="btn-police"
              payload={currentPolice}
              label={currentPolice === policeHead ? "*" : ""}
              fill={currentPolice}
              imgUrl={policeImg}
            />
          )}
          <Button
            id="btn-coach"
            payload={{ type: "coach", id: gameState.night.current.coachLeft }}
            label={gameState.night.current.coachLeft}
            imgUrl={moveCoachImg}
          />
          <Button
            id="btn-alley"
            payload={{ type: "alley", id: gameState.night.current.alleyLeft }}
            label={gameState.night.current.alleyLeft}
            imgUrl={moveAlleyImg}
          />
          <Button
            id="btn-normal"
            payload={{ type: "normal", id: "" }}
            imgUrl={moveNormalImg}
            label={normalMovesLeft}
          />
        </>
      ) : (
        ""
      )}
    </>
  );
}
export default NightLegend;
