import React, { useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { getCandidate } from "../features/candidateSlice";
import { toggleDegree } from "../features/overlaySlice";
import degreeToggleImg from "../images/degree-toggle.jpg";
import Button from "../Button";
function Degree() {
  const dispatch = useDispatch();
  return (
    <div className="">
      <Button
        id="btn-degree"
        imgUrl={degreeToggleImg}
        onClick={() => dispatch(toggleDegree())}
        width={40}
      />
    </div>
  );
}

export default Degree;
