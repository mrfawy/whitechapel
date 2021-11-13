import React from "react";
import { useSelector, useDispatch } from "react-redux";
import Button from "react-bootstrap/Button";
import { reset } from "../features/gameSlice";
function ResetGame() {
  const dispatch = useDispatch();
  const onReset = () => {
    dispatch(reset());
  };
  return <Button onClick={onReset}>Reset Game</Button>;
}

export default ResetGame;
