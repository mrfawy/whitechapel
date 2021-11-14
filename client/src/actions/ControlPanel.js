import React from "react";
import DropdownButton from "react-bootstrap/DropdownButton";
import Dropdown from "react-bootstrap/Dropdown";
import NightLegend from "../NightLegend";
import { useSelector, useDispatch } from "react-redux";
import ResetGame from "./ResetGame";
import BoardView from "./BoardView";
import Candidate from "./Candidate";
import ShortestPath from "./ShortestPath";
function ControlPanel() {
  const dispatch = useDispatch();
  const currentState = useSelector((state) => state.FSM.currentState);
  return (
    <div
      className="night"
      style={{
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-evenly",
      }}
    >
      <ResetGame />
      <BoardView />
      <Candidate />
      <ShortestPath />
      <DropdownButton id="dropdown-basic-button" title="search">
        <Dropdown.Item href="#/action-1">Empty</Dropdown.Item>
        <Dropdown.Item href="#/action-2">Clue</Dropdown.Item>
      </DropdownButton>
      <NightLegend />
      <div>{currentState.name}</div>
      <div>move bobbie</div>
    </div>
  );
}

export default ControlPanel;
