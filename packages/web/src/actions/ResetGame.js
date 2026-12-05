import React from "react";
import { useSelector } from "react-redux";
import Button from "../Button";
import resetGameImg from "../images/reset-game.jpg";
function ResetGame() {
  const socket = useSelector((state) => state.game.socket);
  const roomId = useSelector((state) => state.game.roomId);
  const onReset = () => {
    if (socket != null) {
      socket.emit("newGame", roomId);
    }
  };
  return (
    <Button
      id="btn-reset-game"
      imgUrl={resetGameImg}
      onClick={onReset}
      tooltip="Start a new game"
    />
  );
}

export default ResetGame;
