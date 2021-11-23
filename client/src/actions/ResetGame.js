import React from "react";
import { useDispatch, useSelector } from "react-redux";
import { reset, setGameState } from "../features/gameSlice";
import Button from "../Button";
import resetGameImg from "../images/reset-game.jpg";
import { setCurrentState, START_MOVE_STATE } from "../fsm/FSMSlice";
function ResetGame() {
  const socket = useSelector((state) => state.game.socket);
  const dispatch = useDispatch();
  if (socket != null) {
    socket.on("reset", (gameState) => {
      dispatch(setGameState(gameState));
      dispatch(setCurrentState(START_MOVE_STATE));
    });
  }
  const onReset = () => {
    if (socket != null) {
      socket.emit("reset");
    }
  };
  return <Button id="btn-reset-game" imgUrl={resetGameImg} onClick={onReset} />;
}

export default ResetGame;
