import React from "react";
import { useDispatch } from "react-redux";
import { toggleDegree } from "../features/overlaySlice";
import degreeToggleImg from "../images/degree-toggle.png";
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
        tooltip="Show/hide Degree (number of spot connections)"
      />
    </div>
  );
}

export default Degree;
