import React from "react";
import DropdownButton from "react-bootstrap/DropdownButton";
import Dropdown from "react-bootstrap/Dropdown";
import PlaceKill from "./PlaceKill";
import NightLegend from "../components/nightLegend/NightLegend";
function ControlPanel() {
  return (
    <div
      className="night"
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
      <NightLegend />
      <div>shortest bobbie path</div>
      <div>move bobbie</div>
      <div>show alleys from spot</div>
    </div>
  );
}

export default ControlPanel;
