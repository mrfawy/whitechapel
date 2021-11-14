import React, { useState, useEffect } from "react";
import { useDispatch } from "react-redux";
import { toggleAlley } from "../features/overlaySlice";
import alleyToggleImg from "../images/alley-view.jpg";
import { enterSubState, exitSubState, ALLEY_VIEW_STATE } from "../fsm/FSMSlice";
import Button from "../Button";
function Alley() {
  const dispatch = useDispatch();
  const [toggleSwitch, settoggleSwitch] = useState(false);
  const onToggleAlley = () => {
    if (!toggleSwitch) {
      dispatch(toggleAlley());
      dispatch(enterSubState(ALLEY_VIEW_STATE));
    } else {
      dispatch(toggleAlley());
      dispatch(exitSubState());
    }
    settoggleSwitch(!toggleSwitch);
  };
  return (
    <div className="">
      <Button
        id="btn-alley-toggle"
        imgUrl={alleyToggleImg}
        onClick={onToggleAlley}
        width={40}
      />
    </div>
  );
}

export default Alley;
