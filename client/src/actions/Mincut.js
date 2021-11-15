import React, { useState, useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { toggleMincut } from "../features/overlaySlice";
import mincutImg from "../images/mincut.png";
import { enterSubState, exitSubState, MINCUT_STATE } from "../fsm/FSMSlice";
import Button from "../Button";
function MinCut() {
  const dispatch = useDispatch();
  const [toggleSwitch, settoggleSwitch] = useState(false);
  const paths = useSelector((state) => state.path.paths);
  const currentPathIdx = useSelector((state) => state.path.currentPathIdx);
  const onToggleMincut = () => {
    if (!toggleSwitch) {
      dispatch(toggleMincut());
      dispatch(enterSubState(MINCUT_STATE));
    } else {
      dispatch(toggleMincut());
      dispatch(exitSubState());
    }
    settoggleSwitch(!toggleSwitch);
  };
  return (
    <div className="">
      <Button
        id="btn-mincut-toggle"
        imgUrl={mincutImg}
        onClick={onToggleMincut}
        width={40}
      />
    </div>
  );
}

export default MinCut;
