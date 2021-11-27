import React, { useState } from "react";
import { useSelector, useDispatch } from "react-redux";
import { togglePath } from "../features/overlaySlice";
import shortestToggleImg from "../images/shortest-path.png";
import { prevPath, nextPath } from "../features/pathSlice";
import {
  enterSubState,
  exitSubState,
  SHORTEST_PATH_STATE,
} from "../fsm/FSMSlice";
import Button from "../Button";
function ShortestPath() {
  const dispatch = useDispatch();
  const [toggleSwitch, settoggleSwitch] = useState(false);
  const currentPathIdx = useSelector((state) => state.path.currentPathIdx);
  const onToggleShortest = () => {
    if (!toggleSwitch) {
      dispatch(togglePath());
      dispatch(enterSubState(SHORTEST_PATH_STATE));
    } else {
      dispatch(togglePath());
      dispatch(exitSubState());
    }
    settoggleSwitch(!toggleSwitch);
  };
  const onWheel = (ev) => {
    const minDelta = 50;
    if (ev.deltaY < 0 && Math.abs(ev.deltaY) > minDelta) {
      dispatch(prevPath());
    } else if (ev.deltaY > minDelta) {
      dispatch(nextPath());
    }
  };
  return (
    <div className="" onWheel={onWheel}>
      <Button
        id="btn-shortestpath-toggle"
        imgUrl={shortestToggleImg}
        onClick={onToggleShortest}
        label={currentPathIdx}
        tooltip="Show/hide Shortest paths(ctrl for simple paths, wheel to switch)"
      />
    </div>
  );
}

export default ShortestPath;
