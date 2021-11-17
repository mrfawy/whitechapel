import "./App.css";
import React, { useState, useEffect } from "react";
import Board from "./Board";
import ControlPanel from "./actions/ControlPanel";
import MoveLegend from "./MoveLegend";
import MessageBoard from "./actions/MessageBoard";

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
    <div className="app">
      <Board
        width={screenSize.dynamicWidth}
        height={screenSize.dynamicHeight}
      />
      <ControlPanel />
      <MessageBoard />
    </div>
  );
}

export default App;
