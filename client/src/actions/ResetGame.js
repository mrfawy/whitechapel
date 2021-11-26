import React from "react";
import { useDispatch, useSelector } from "react-redux";
import { reset, setGameState } from "../features/gameSlice";
import Button from "../Button";
import resetGameImg from "../images/reset-game.jpg";
import { setCurrentState, START_MOVE_STATE } from "../fsm/FSMSlice";
function ResetGame() {
  const socket = useSelector((state) => state.game.socket);
  const roomId = useSelector((state) => state.game.roomId);
  const dispatch = useDispatch();
  const onReset = () => {
    if (socket != null) {
      socket.emit("newGame", roomId);
    }
  };
  return <Button id="btn-reset-game" imgUrl={resetGameImg} onClick={onReset} />;
}

export default ResetGame;
