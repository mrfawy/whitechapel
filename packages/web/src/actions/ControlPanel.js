import React, { useState } from "react";
import Draggable from "react-draggable";
import NightLegend from "../NightLegend";
import ResetGame from "./ResetGame";
import BoardView from "./BoardView";
import Candidate from "./Candidate";
import Alley from "./Alley";
import Degree from "./Degree";
import ShortestPath from "./ShortestPath";
import Mincut from "./Mincut";
import Future from "./Future";
import backgroundImg from "../images/background.jpg";
import Hideout from "./Hideout";
function ControlPanel() {
  const [orientation, setorientation] = useState("column");

  const onDrag = (ev) => {
    // flip layout direction if dragged to certain ratio of screen
    const ratio = 0.1;
    if (
      ev.y < window.innerHeight * ratio ||
      ev.y > window.innerHeight * (1 - ratio)
    ) {
      setorientation("row");
    } else {
      setorientation("column");
    }
  };
  return (
    <Draggable onDrag={onDrag}>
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
        <Hideout />
        <ShortestPath />
        <NightLegend />
      </div>
    </Draggable>
  );
}

export default ControlPanel;
