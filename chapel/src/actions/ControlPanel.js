import React from "react";
import DropdownButton from "react-bootstrap/DropdownButton";
import Dropdown from "react-bootstrap/Dropdown";
import PlaceKill from "./PlaceKill";
import NightLegend from "../components/nightLegend/NightLegend";
import Button from "@restart/ui/esm/Button";
import { useSelector, useDispatch } from "react-redux";
import { getCandidate } from "../features/candidateSlice";
import MoveNext from "./MoveNext";
import BoardView from "./BoardView";
import Candidate from "./Candidate";
import ShortestPath from "./ShortestPath";
function ControlPanel() {
  const dispatch = useDispatch();

  const onClick = () => dispatch(getCandidate());
  const candidate = useSelector((state) => state.candidate.data);
  return (
    <div
      className="night"
      style={{
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-evenly",
      }}
    >
      <BoardView />
      <PlaceKill />
      <Candidate />
      <ShortestPath />
      <MoveNext />
      <DropdownButton id="dropdown-basic-button" title="search">
        <Dropdown.Item href="#/action-1">Empty</Dropdown.Item>
        <Dropdown.Item href="#/action-2">Clue</Dropdown.Item>
      </DropdownButton>
      <NightLegend />
      <div>shortest bobbie path</div>
      <div>move bobbie</div>
      <div>show alleys from spot</div>
    </div>
  );
}

export default ControlPanel;
