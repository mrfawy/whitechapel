import React, { useState, useEffect } from "react";
import DropdownButton from "react-bootstrap/DropdownButton";
import Dropdown from "react-bootstrap/Dropdown";
import Board from "./Board";
import Night from "./Night";
import PlaceKill from "./actions/PlaceKill";
import ControlPanel from "./actions/ControlPanel";

const nightBarHeight = 50;
function App() {
  const [screenSize, updateDimension] = useState({
    dynamicWidth: window.innerWidth,
    dynamicHeight: window.innerHeight,
  });
  const setDimension = () => {
    updateDimension({
      dynamicWidth: window.innerWidth,
      dynamicHeight: window.innerHeight,
    });
  };
  useEffect(() => {
    window.addEventListener("resize", setDimension);

    return () => {
      window.removeEventListener("resize", setDimension);
    };
  }, [screenSize]);

  return (
    <div className="app" style={{ display: "flex" }}>
      <div>
        <Board
          width={screenSize.dynamicWidth * 0.8}
          height={screenSize.dynamicHeight - nightBarHeight}
        />
        <Night width={screenSize.dynamicWidth * 0.8} height={nightBarHeight} />
      </div>
      <ControlPanel />
    </div>
  );
}

export default App;
