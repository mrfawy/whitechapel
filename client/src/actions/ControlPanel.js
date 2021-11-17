import React from "react";
import NightLegend from "../NightLegend";
import { useSelector } from "react-redux";
import ResetGame from "./ResetGame";
import BoardView from "./BoardView";
import Candidate from "./Candidate";
import Alley from "./Alley";
import Degree from "./Degree";
import ShortestPath from "./ShortestPath";
import Mincut from "./Mincut";
import Future from "./Future";
function ControlPanel() {
  const currentState = useSelector((state) => state.FSM.currentState);
  return (
    <div
      className="control-panel"
      style={{
        position: "absolute",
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
          <Mincut />
          <Degree />
        </div>
        <ShortestPath />
      </div>
      <NightLegend />
      <div className="message-board">{currentState.name}</div>
    </div>
  );
}

export default ControlPanel;
