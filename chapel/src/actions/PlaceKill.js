import React from "react";
import Button from "react-bootstrap/Button";
import { useSelector, useDispatch } from "react-redux";
import { addKill } from "../features/gameSlice";
function PlaceKill() {
  const dispatch = useDispatch();
  const onKill = () => {
    dispatch(addKill({ spot: "n0" }));
  };
  return <Button onClick={onKill}>Place kill</Button>;
}

export default PlaceKill;
