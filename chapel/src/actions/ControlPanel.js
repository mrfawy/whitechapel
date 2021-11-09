import React from "react";
import DropdownButton from "react-bootstrap/DropdownButton";
import Dropdown from "react-bootstrap/Dropdown";
import PlaceKill from "./PlaceKill";
function ControlPanel() {
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-evenly",
      }}
    >
      <PlaceKill />
      <DropdownButton id="dropdown-basic-button" title="search">
        <Dropdown.Item href="#/action-1">Empty</Dropdown.Item>
        <Dropdown.Item href="#/action-2">Clue</Dropdown.Item>
      </DropdownButton>
      <DropdownButton id="dropdown-basic-button" title="Next">
        <Dropdown.Item href="#/action-1">Step</Dropdown.Item>
        <Dropdown.Item href="#/action-2">Alley</Dropdown.Item>
        <Dropdown.Item href="#/action-3">Coach</Dropdown.Item>
      </DropdownButton>
      <div>
        <p>next Coach</p>
      </div>
      <div>
        <p>shortest bobbie path</p>
      </div>
      <div>
        <p>move bobbie</p>
      </div>
    </div>
  );
}

export default ControlPanel;
