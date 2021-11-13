import React from "react";
import ButtonGroup from "react-bootstrap/ButtonGroup";
import Button from "react-bootstrap/Button";
import { useSelector, useDispatch } from "react-redux";
import { moveNormal, moveAlley, moveCoach } from "../features/gameSlice";
function MoveNext() {
  const onNormal = () => {
    dispatch(moveNormal());
  };
  const onAlley = () => {
    dispatch(moveAlley());
  };
  const onCoach = () => {
    dispatch(moveCoach());
  };
  const dispatch = useDispatch();
  return (
    <ButtonGroup aria-label="Basic example">
      <Button variant="secondary" onClick={onNormal}>
        Step
      </Button>
      <Button variant="secondary" onClick={onAlley}>
        Alley
      </Button>
      <Button variant="secondary" onClick={onCoach}>
        Coach
      </Button>
    </ButtonGroup>
  );
}

export default MoveNext;
