import React, { useEffect } from "react";
import { useSelector } from "react-redux";
import Button from "./Button";
import moveAlleyImg from "./images/move-alley.png";
import moveCoachImg from "./images/move-coach.png";
import moveNormalImg from "./images/move-normal.png";
import nightImg from "./images/night.png";
function romanize(num) {
  if (isNaN(num) || num > 4) return NaN;
  if (num === 4) {
    return "IV";
  } else return "I".repeat(num);
}
function NightLegend() {
  const gameState = useSelector((state) => state.game.gameState);
  const isJackTurn = useSelector((state) => state.game.isJackTurn);
  useEffect(() => {}, [gameState, isJackTurn]);
  const normalMovesLeft =
    gameState != null && gameState.night.current.moves.some((e) => e.hasJack)
      ? gameState.night.current.moves.length -
        gameState.night.current.moves.findIndex((e) => e.hasJack) -
        1
      : "";
  return (
    <>
      {gameState != null ? (
        <>
          <Button
            id="btn-night"
            payload={gameState.night.current}
            label={romanize(gameState.night.current.id)}
            imgUrl={nightImg}
            tooltip="Declare reached hideout and advance night"
          />
          <Button
            id="btn-coach"
            payload={{ type: "coach", id: gameState.night.current.coachLeft }}
            label={gameState.night.current.coachLeft}
            imgUrl={moveCoachImg}
            tooltip="Special move Coach"
          />
          <Button
            id="btn-alley"
            payload={{ type: "alley", id: gameState.night.current.alleyLeft }}
            label={gameState.night.current.alleyLeft}
            imgUrl={moveAlleyImg}
            tooltip="Special move Alley"
          />
          <Button
            id="btn-normal"
            payload={{ type: "normal", id: "" }}
            imgUrl={moveNormalImg}
            label={normalMovesLeft}
            tooltip="Normal move"
          />
        </>
      ) : (
        ""
      )}
    </>
  );
}
export default NightLegend;
