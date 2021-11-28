import React, { useState } from "react";
import Draggable from "react-draggable";
import { BrowserView, MobileView } from "react-device-detect";
import ControlPanelContents from "./ControlPanelContents";
function ControlPanel() {
  const [orientation, setorientation] = useState("column");

  const onDrag = (ev) => {
    // flip layout direction if dragged to certain ratio of screen
    const ratio = 0.1;
    if (
      ev.y < window.innerHeight * ratio ||
      ev.y > window.innerHeight * (1 - ratio)
    ) {
      setorientation("row");
    } else {
      setorientation("column");
    }
  };
  return (
    <>
      <BrowserView>
        {/* Dragging doesn't work with touch, it hides onClicks with the dragging div */}
        <Draggable onDrag={onDrag}>
          <ControlPanelContents orientation={orientation} />
        </Draggable>
      </BrowserView>
      <MobileView>
        <ControlPanelContents orientation={orientation} />
      </MobileView>
    </>
  );
}

export default ControlPanel;
