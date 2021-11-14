import "./App.css";
import React, { useState, useEffect } from "react";
import Board from "./Board";
import ControlPanel from "./actions/ControlPanel";
import MoveLegend from "./MoveLegend";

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
    <div
      className="app"
      style={{ display: "flex", flexFlow: "row", flexWrap: "wrap" }}
      onWheel={(ev) => console.log(ev)}
    >
      <Board
        width={screenSize.dynamicWidth * 0.8}
        height={screenSize.dynamicHeight - nightBarHeight}
      />
      <ControlPanel />
      <MoveLegend />
    </div>
  );
}

export default App;
