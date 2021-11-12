import React, { useState, useEffect } from "react";
import ButtonGroup from "react-bootstrap/ButtonGroup";
import Button from "react-bootstrap/Button";
import { useSelector, useDispatch } from "react-redux";
import {
  showBoth,
  showJack,
  showPolice,
  getGraph,
  getGraphJack,
  getGraphPolice,
} from "../features/boardSlice";

function BoardView() {
  const dispatch = useDispatch();
  const [selectedView, setselectedView] = useState(null);
  const onBoth = () => {
    dispatch(showBoth());
    setselectedView("Both");
  };
  const onJack = () => {
    dispatch(showJack());
    setselectedView("Jack");
  };
  const onPolice = () => {
    dispatch(showPolice());
    setselectedView("Police");
  };
  useEffect(() => {
    dispatch(getGraph());
    dispatch(getGraphJack());
    dispatch(getGraphPolice());
    onBoth();
  }, []);
  return (
    <ButtonGroup aria-label="Basic example">
      <Button variant="secondary" onClick={onBoth}>
        Both
      </Button>
      <Button variant="secondary" onClick={onJack}>
        Jack
      </Button>
      <Button variant="secondary" onClick={onPolice}>
        Police
      </Button>
    </ButtonGroup>
  );
}

export default BoardView;
