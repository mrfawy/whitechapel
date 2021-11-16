import React, { useState, useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { toggleMincut } from "../features/overlaySlice";
// import futureImg from "../images/future.png";
import futureImg from "../images/anim.gif";
import { enterSubState, exitSubState, MINCUT_STATE } from "../fsm/FSMSlice";
import Button from "../Button";
function Future() {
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
    <Button
      id="btn-future-toggle"
      imgUrl={futureImg}
      onClick={onToggleMincut}
      width={40}
    />
  );
}

export default Future;
