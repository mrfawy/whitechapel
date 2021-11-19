import React, { useState, useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import { toggleFuture } from "../features/overlaySlice";
// import futureImg from "../images/future.png";
import futureImg from "../images/future.png";
import { enterSubState, exitSubState, FUTURE_STATE } from "../fsm/FSMSlice";
import { getFuture, nextFuture, prevFuture } from "../features/futureSlice";
import Button from "../Button";

const k = 5; //steps in future to load
function Future() {
  const dispatch = useDispatch();
  const [toggleSwitch, settoggleSwitch] = useState(false);
  const futureList = useSelector((state) => state.future.data);
  const currentFutureIdx = useSelector(
    (state) => state.future.currentFutureIdx
  );
  const onToggleFuture = () => {
    if (!toggleSwitch) {
      dispatch(getFuture({ k: k }));
    } else {
      dispatch(toggleFuture());
      dispatch(exitSubState());
    }
    settoggleSwitch(!toggleSwitch);
  };
  const onWheel = (ev) => {
    const minDelta = 50;
    if (ev.deltaY < 0 && Math.abs(ev.deltaY) > minDelta) {
      dispatch(prevFuture());
    } else if (ev.deltaY > minDelta) {
      dispatch(nextFuture());
    }
  };
  return (
    <div className="" onWheel={onWheel}>
      <Button
        id="btn-future-toggle"
        imgUrl={futureImg}
        onClick={onToggleFuture}
        label={toggleSwitch ? currentFutureIdx + 1 : ""}
      />
    </div>
  );
}

export default Future;
