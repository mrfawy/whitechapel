import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";

export const pathSlice = createSlice({
  name: "path",
  initialState: {
    paths: null,
    status: null,
    currentPathIdx: null,
  },
  reducers: {
    nextPath(state) {
      state.currentPathIdx =
        state.currentPathIdx === state.paths.length - 1
          ? 0
          : state.currentPathIdx + 1;
    },
    prevPath(state) {
      state.currentPathIdx =
        state.currentPathIdx === 0
          ? state.paths.length - 1
          : state.currentPathIdx - 1;
    },
    setShortestPaths: (state, { type, payload }) => {
      state.paths = payload;
      if (payload) {
        state.currentPathIdx = 0;
      }
    },
    setSimplePaths: (state, { type, payload }) => {
      state.paths = payload;
      if (payload) {
        state.currentPathIdx = 0;
      }
    },
  },
  extraReducers: {},
});

export const { nextPath, prevPath, setShortestPaths, setSimplePaths } =
  pathSlice.actions;
export default pathSlice.reducer;
