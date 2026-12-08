import React from "react";
import { useDispatch } from "react-redux";
import { toggleHideout } from "../features/overlaySlice";
import hideoutImg from "../images/hideout.png";
import Button from "../Button";
function Hideout() {
  const dispatch = useDispatch();
  const onHideout = () => dispatch(toggleHideout());
  return (
    <div className="">
      <Button
        id="btn-hideout"
        imgUrl={hideoutImg}
        onClick={onHideout}
        tooltip="Show/hide Hideouts (over nights)"
      />
    </div>
  );
}

export default Hideout;
