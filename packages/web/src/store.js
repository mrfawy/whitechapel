import { configureStore } from "@reduxjs/toolkit";
import boardReducer from "./features/boardSlice";
import candidateReducer from "./features/candidateSlice";
import futureReducer from "./features/futureSlice";
import degreeReducer from "./features/degreeSlice";
import gameReducer from "./features/gameSlice";
import pathReducer from "./features/pathSlice";
import mincutReducer from "./features/mincutSlice";
import overlayReducer from "./features/overlaySlice";
import alleyReducer from "./features/alleySlice";
import FSMReducer from "./fsm/FSMSlice";
const store = configureStore({
  reducer: {
    game: gameReducer,
    board: boardReducer,
    path: pathReducer,
    mincut: mincutReducer,
    candidate: candidateReducer,
    future: futureReducer,
    degree: degreeReducer,
    alley: alleyReducer,
    overlay: overlayReducer,
    FSM: FSMReducer,
  },
  middleware: (getDefaultMiddleware) =>
    getDefaultMiddleware({
      serializableCheck: false,
    }),
});

export default store;
