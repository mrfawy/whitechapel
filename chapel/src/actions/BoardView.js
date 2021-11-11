import React, { useState, useEffect } from "react";
import ButtonGroup from "react-bootstrap/ButtonGroup";
import Button from "react-bootstrap/Button";
import { useSelector, useDispatch } from "react-redux";
import { getGraph, getGraphJack, getGraphPolice } from "../features/boardSlice";
import { moveNormal, moveAlley, moveCoach } from "../features/moveNextSlice";

function BoardView() {
  const dispatch = useDispatch();
  const [selectedView, setselectedView] = useState(null);
  const showBoth = () => {
    dispatch(getGraph());
    setselectedView("");
  };
  const showJack = () => {
    dispatch(getGraphJack());
  };
  const showPolice = () => {
    dispatch(getGraphPolice());
  };
  useEffect(() => {
    showBoth();
  }, []);
  return (
    <ButtonGroup aria-label="Basic example">
      <Button variant="secondary" onClick={showBoth}>
        Both
      </Button>
      <Button variant="secondary" onClick={showJack}>
        Jack
      </Button>
      <Button variant="secondary" onClick={showPolice}>
        Police
      </Button>
    </ButtonGroup>
  );
}

export default BoardView;
