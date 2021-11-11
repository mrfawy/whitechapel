import React from "react";
import { useSelector, useDispatch } from "react-redux";
import { getCandidate } from "../features/candidateSlice";
import Button from "@restart/ui/esm/Button";

function Candidate() {
  const dispatch = useDispatch();
  const showCandidate = () => dispatch(getCandidate());
  return <Button onClick={showCandidate}>Candidates</Button>;
}

export default Candidate;
