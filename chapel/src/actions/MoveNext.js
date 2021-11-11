import React from "react";
import DropdownButton from "react-bootstrap/DropdownButton";
import Dropdown from "react-bootstrap/Dropdown";
import { useSelector, useDispatch } from "react-redux";
import { moveNormal, moveAlley, moveCoach } from "../features/moveNextSlice";
function MoveNext() {
  const dispatch = useDispatch();
  return (
    <DropdownButton id="dropdown-basic-button" title="MoveNext">
      <Dropdown.Item onClick={() => dispatch(moveNormal())}>Step</Dropdown.Item>
      <Dropdown.Item onClick={() => dispatch(moveAlley())}>Alley</Dropdown.Item>
      <Dropdown.Item onClick={() => dispatch(moveCoach())}>Coach</Dropdown.Item>
    </DropdownButton>
  );
}

export default MoveNext;
