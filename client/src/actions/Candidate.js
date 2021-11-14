import React, { useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { getCandidate } from "../features/candidateSlice";
import { toggleCandidate } from "../features/overlaySlice";
import candidateToggleImg from "../images/candidate-toggle.jpg";
import Button from "../Button";
function Candidate() {
  const dispatch = useDispatch();
  const gameState = useSelector((state) => state.game.gameState);
  const showCandidate = () => dispatch(getCandidate());
  useEffect(() => {
    showCandidate();
  }, []);

  return (
    <div className="">
      <Button
        id="btn-candidate"
        imgUrl={candidateToggleImg}
        onClick={() => dispatch(toggleCandidate())}
        width={40}
      />
    </div>
  );
}

export default Candidate;
