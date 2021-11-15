import React from "react";
import DropdownButton from "react-bootstrap/DropdownButton";
import Dropdown from "react-bootstrap/Dropdown";
import NightLegend from "../NightLegend";
import { useSelector, useDispatch } from "react-redux";
import ResetGame from "./ResetGame";
import BoardView from "./BoardView";
import Candidate from "./Candidate";
import Alley from "./Alley";
import Degree from "./Degree";
import ShortestPath from "./ShortestPath";
import Mincut from "./Mincut";
import Future from "./Future";
function ControlPanel() {
  const dispatch = useDispatch();
  const currentState = useSelector((state) => state.FSM.currentState);
  return (
    <div
      className="control-panel"
      style={{
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-evenly",
      }}
    >
      <ResetGame />
      <div>
        <BoardView />
        <div
          style={{
            display: "flex",
            flexDirection: "row",
            flexWrap: "wrap",
          }}
        >
          <Candidate />
          <Future />
        </div>
        <div
          style={{
            display: "flex",
            flexDirection: "row",
            flexWrap: "wrap",
          }}
        >
          <Alley />
          <Degree />
          <Mincut />
        </div>
        <ShortestPath />
      </div>
      <NightLegend />
      <div class="message-board">{currentState.name}</div>
    </div>
  );
}

export default ControlPanel;
