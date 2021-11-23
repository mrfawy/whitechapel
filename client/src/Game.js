import React, { useState, useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { setGameState } from "./features/gameSlice";
import Graph from "./Graph";

function Game() {
  const socket = useSelector((state) => state.game.socket);
  const dispatch = useDispatch();

  useEffect(() => {
    if (socket != null) {
      socket.on("gameState", (gameState) => {
        dispatch(setGameState(gameState));
      });
    }
  }, [socket]);
  return <Graph disabled={false} />;
}

export default Game;
