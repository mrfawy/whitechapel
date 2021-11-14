import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import { moveNormal, moveAlley, moveCoach } from "./features/gameSlice";
import Move from "./Move";
import Night from "./Night";
const width = 50;
const margin = { top: 2 };

function NightLegend() {
  const dispatch = useDispatch();
  const gameState = useSelector((state) => state.game.gameState);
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
          <Night />
          <Move
            move={{ type: "coach", id: gameState.night.current.coachLeft }}
            onClick={onCoach}
          />
          <Move
            move={{ type: "alley", id: gameState.night.current.alleyLeft }}
            onClick={onAlley}
          />
          <Move move={{ type: "normal", id: "" }} onClick={onNormal} />
        </>
      ) : (
        ""
      )}
    </div>
  );
}
export default NightLegend;
