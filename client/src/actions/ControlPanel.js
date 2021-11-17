import React, { useState } from "react";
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
import backgroundImg from "../images/background.jpg";
import Draggable from "react-draggable";
function ControlPanel() {
  const currentState = useSelector((state) => state.FSM.currentState);
  const [orientation, setorientation] = useState("column");
  return (
    <Draggable axis="x">
      <div
        className="control-panel"
        style={{
          position: "absolute",
          top: 20,
          left: 10,
          padding: 3,
          background: `linear-gradient(rgba(215, 130, 130,.5), rgba(76,11,11,.5)),url(${backgroundImg})`,
          borderRadius: 20,
          display: "flex",
          flexDirection: orientation,
          alignContent: "center",
        }}
      >
        <ResetGame />
        <BoardView />

        <Candidate />
        <Future />

        <Alley />
        <Mincut />
        <Degree />

        <ShortestPath />
        <NightLegend />
      </div>
    </Draggable>
  );
}

export default ControlPanel;
