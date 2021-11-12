import React from "react";
import reactDom from "react-dom";
import App from "./App";
import "bootstrap/dist/css/bootstrap.min.css";
import { configureStore } from "@reduxjs/toolkit";
import { Provider } from "react-redux";
import nightReducer from "./features/night";
import boardReducer from "./features/boardSlice";
import candidateReducer from "./features/candidateSlice";
import degreeReducer from "./features/degreeSlice";
import gameReducer from "./features/gameSlice";
import pathReducer from "./features/pathSlice";
import overlayReducer from "./features/overlaySlice";
const store = configureStore({
  reducer: {
    game: gameReducer,
    board: boardReducer,
    path: pathReducer,
    night: nightReducer,
    candidate: candidateReducer,
    degree: degreeReducer,
    overlay: overlayReducer,
  },
});
reactDom.render(
  <React.StrictMode>
    <Provider store={store}>
      <App />
    </Provider>
  </React.StrictMode>,
  document.getElementById("root")
);
