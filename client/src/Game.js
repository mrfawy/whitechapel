import React, { useState, useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { setGameState } from "./features/gameSlice";
import { changeCurrentState } from "./fsm/FSMSlice";
import Graph from "./Graph";

function Game() {
  const socket = useSelector((state) => state.game.socket);
  const gameState = useSelector((state) => state.game.gameState);
  const roomId = useSelector((state) => state.game.roomId);
  const dispatch = useDispatch();

  useEffect(() => {
    if (socket != null) {
      socket.on("gameState", (gameState) => {
        dispatch(setGameState(gameState));
      });
      socket.on("state/changed", () => {
        socket.emit("gameState", roomId);
      });
    }
  }, [socket]);
  useEffect(() => {
    dispatch(changeCurrentState(null));
  }, [gameState]);
  return <Graph disabled={false} />;
}

export default Game;
