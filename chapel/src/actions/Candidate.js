import React, { useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { getCandidate } from "../features/candidateSlice";
import Button from "react-bootstrap/Button";
function Candidate() {
  const dispatch = useDispatch();
  const gameState = useSelector((state) => state.game.gameState);
  const showCandidate = () => dispatch(getCandidate());
  useEffect(() => {
    showCandidate();
  }, [gameState]);
  return <Button onClick={showCandidate}>Candidates</Button>;
}

export default Candidate;
