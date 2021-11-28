import "./App.css";
import React, { useState, useEffect } from "react";
import Board from "./Board";
import { useDispatch } from "react-redux";
import ControlPanel from "./actions/ControlPanel";
import MessageBoard from "./actions/MessageBoard";
import TurnViewer from "./TurnViewer";
import { config } from "./config";
import socketIOClient from "socket.io-client";
import { setSocket } from "./features/gameSlice";
function App() {
  const dispatch = useDispatch();
  const [screenSize, updateDimension] = useState({
    dynamicWidth: window.innerWidth,
    dynamicHeight: window.innerHeight,
  });
  const setDimension = () => {
    updateDimension({
      dynamicWidth: window.innerWidth,
      dynamicHeight: window.innerHeight,
    });
  };
  useEffect(() => {
    const socket = socketIOClient(config.API_URL);
    socket.on("connect", (data) => {
      dispatch(setSocket(socket));
      console.log("socketIO connected..." + data);
    });
  }, []);

  useEffect(() => {
    window.addEventListener("resize", setDimension);

    return () => {
      window.removeEventListener("resize", setDimension);
    };
  }, [screenSize]);

  return (
    <div className="app">
      <Board
        width={screenSize.dynamicWidth}
        height={screenSize.dynamicHeight}
      />
      <ControlPanel />
      <MessageBoard />
      <TurnViewer />
    </div>
  );
}

export default App;
