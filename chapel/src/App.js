import React, { useState, useEffect } from "react";
import DropdownButton from "react-bootstrap/DropdownButton";
import Button from "react-bootstrap/Button";
import Dropdown from "react-bootstrap/Dropdown";
import Board from "./Board";
import Night from "./Night";
import PlaceKill from "./actions/PlaceKill";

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

  const [actionState, setActionState] = useState({
    action: null,
    highlightedNode: null,
  });

  return (
    <div className="app" style={{ display: "flex" }}>
      <div>
        <Night width={screenSize.dynamicWidth * 0.8} height={nightBarHeight} />
        <Board
          width={screenSize.dynamicWidth * 0.8}
          height={screenSize.dynamicHeight - nightBarHeight}
        />
      </div>
      <div>
        <p>controls here </p>
        <PlaceKill />

        <DropdownButton id="dropdown-basic-button" title="Next">
          <Dropdown.Item href="#/action-1">Step</Dropdown.Item>
          <Dropdown.Item href="#/action-2">Alley</Dropdown.Item>
          <Dropdown.Item href="#/action-3">Coach</Dropdown.Item>
        </DropdownButton>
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
