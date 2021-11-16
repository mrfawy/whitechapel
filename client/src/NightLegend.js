import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import Button from "./Button";
import { moveNormal, moveAlley, moveCoach } from "./features/gameSlice";
import moveAlleyImg from "./images/move-alley.jpg";
import moveCoachImg from "./images/move-coach.jpg";
import moveNormalImg from "./images/move-normal.jpg";
import nightImg from "./images/night.png";
import policeImg from "./images/police-helmet.png";
import jackImg from "./images/jack-ripper.jpg";
const width = 50;
const margin = { top: 2 };

function NightLegend() {
  const dispatch = useDispatch();
  const gameState = useSelector((state) => state.game.gameState);
  const currentPoliceIdx = useSelector((state) => state.game.currentPoliceIdx);
  const policeHead =
    gameState != null ? gameState.night.current.police[0].id : null;
  const currentPolice =
    gameState != null && currentPoliceIdx != null
      ? gameState.night.current.police[currentPoliceIdx].id
      : null;
  return (
    <div className="nightLegend">
      {gameState && gameState.night.current ? (
        <>
          <div className="nightLegendMoves">
            <Button
              id="btn-night"
              payload={gameState.night.current}
              label={gameState.night.current.id}
              imgUrl={nightImg}
            />
            <Button
              id="btn-police"
              payload={currentPolice}
              label={currentPolice === policeHead ? "*" : ""}
              fill={currentPolice}
              imgUrl={policeImg}
            />
          </div>
          <div className="nightLegendMoves">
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
            />
          </div>
        </>
      ) : (
        ""
      )}
    </div>
  );
}
export default NightLegend;
