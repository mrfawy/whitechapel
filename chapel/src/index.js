import React from "react";
import reactDom from "react-dom";
import App from "./App";
import "bootstrap/dist/css/bootstrap.min.css";
import { configureStore } from "@reduxjs/toolkit";
import { Provider } from "react-redux";
import nightReducer from "./features/night";
import boardReducer from "./features/boardSlice";
import candidateReducer from "./features/candidateSlice";
import moveNextReducer from "./features/moveNextSlice";
import pathReducer from "./features/pathSlice";
const store = configureStore({
  reducer: {
    night: nightReducer,
    board: boardReducer,
    candidate: candidateReducer,
    moveNext: moveNextReducer,
    path: pathReducer,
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
