import React, { useState, useEffect } from "react";
import Board from "./Board";

function App() {
  const [screenSize, getDimension] = useState({
    dynamicWidth: window.innerWidth,
    dynamicHeight: window.innerHeight,
  });
  const setDimension = () => {
    getDimension({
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
          height={screenSize.dynamicHeight}
        />
      </div>
      <div>
        <p>controls here </p>
        <div>
          {" "}
          <p>next </p>{" "}
        </div>
        <div>
          {" "}
          <p>next Alley</p>{" "}
        </div>
        <div>
          {" "}
          <p>next Coach</p>{" "}
        </div>
        <div>
          <p>shortest bobbie path</p>
        </div>
        <div>
          <p>move bobbie</p>
        </div>
      </div>
    </div>
  );
}

export default App;
