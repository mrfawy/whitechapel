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
import { Toaster } from "react-hot-toast";
import backgroundImg from "./images/background.jpg";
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
      <Toaster
        position="top-center"
        reverseOrder={false}
        toastOptions={{
          className: "",
          style: {
            border: "1px solid #713200",
            opacity: 0.7,
            padding: 5,
            borderRadius: 10,
            color: "whitesmoke",
            background: `linear-gradient(rgba(215, 130, 130,.2), rgba(76,11,11,.2)),url(${backgroundImg})`,
          },
        }}
      />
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
