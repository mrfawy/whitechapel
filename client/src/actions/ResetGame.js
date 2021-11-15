import React from "react";
import { useSelector, useDispatch } from "react-redux";
import { reset } from "../features/gameSlice";
import Button from "../Button";
import resetGameImg from "../images/reset-game.jpg";
function ResetGame() {
  const dispatch = useDispatch();
  const onReset = () => {
    dispatch(reset());
  };
  return (
    <Button
      id="btn-reset-game"
      imgUrl={resetGameImg}
      onClick={onReset}
      width={40}
    />
  );
}

export default ResetGame;
