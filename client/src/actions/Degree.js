import React, { useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { toggleDegree } from "../features/overlaySlice";
import degreeToggleImg from "../images/degree-toggle.jpg";
import Button from "../Button";
function Degree() {
  const dispatch = useDispatch();
  const onDegree = () => dispatch(toggleDegree());
  return (
    <div className="">
      <Button
        id="btn-degree"
        imgUrl={degreeToggleImg}
        onClick={onDegree}
        width={40}
      />
    </div>
  );
}

export default Degree;
