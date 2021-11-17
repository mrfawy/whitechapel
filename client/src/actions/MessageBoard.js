import React from "react";
import Draggable from "react-draggable";

import backgroundImg from "../images/background.jpg";
function MessageBoard() {
  return (
    <Draggable>
      <div
        style={{
          position: "absolute",
          top: 20,
          right: 10,
          maxWidth: 250,
          maxHeight: 50,
          overflow: "hidden",
          padding: 10,
          background: `linear-gradient(rgba(215, 130, 130,.2), rgba(76,11,11,.2)),url(${backgroundImg})`,
          opacity: 0.7,
          borderRadius: 10,
          color: "whitesmoke",
        }}
      >
        Messages will go here....
      </div>
    </Draggable>
  );
}

export default MessageBoard;
