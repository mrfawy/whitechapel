import React from "react";
import { useDispatch } from "react-redux";
import { toggleCandidate } from "../features/overlaySlice";
import candidateToggleImg from "../images/candidate-toggle.png";
import Button from "../Button";
function Candidate() {
  const dispatch = useDispatch();

  return (
    <Button
      id="btn-candidate"
      imgUrl={candidateToggleImg}
      onClick={() => dispatch(toggleCandidate())}
      tooltip="Show/hide candidates"
    />
  );
}

export default Candidate;
