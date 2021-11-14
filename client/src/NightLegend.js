import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import { moveNormal, moveAlley, moveCoach } from "./features/gameSlice";
import Move from "./Move";
import Night from "./Night";
import Police from "./Police";
const width = 50;
const margin = { top: 2 };

function NightLegend() {
  const dispatch = useDispatch();
  const gameState = useSelector((state) => state.game.gameState);
  const policeHead =
    gameState != null ? gameState.night.current.police.head : null;
  const onNormal = () => {
    dispatch(moveNormal());
  };
  const onAlley = () => {
    dispatch(moveAlley());
  };
  const onCoach = () => {
    dispatch(moveCoach());
  };
  return (
    <div className="nightLegend">
      {gameState && gameState.night.current ? (
        <>
          <div className="nightLegendMoves">
            <Night />
            {policeHead != null ? <Police police={policeHead} /> : <></>}
          </div>
          <div className="nightLegendMoves">
            <Move
              move={{ type: "coach", id: gameState.night.current.coachLeft }}
              onClick={onCoach}
            />
            <Move
              move={{ type: "alley", id: gameState.night.current.alleyLeft }}
              onClick={onAlley}
            />
            <Move move={{ type: "normal", id: "" }} onClick={onNormal} />
          </div>
        </>
      ) : (
        ""
      )}
    </div>
  );
}
export default NightLegend;
