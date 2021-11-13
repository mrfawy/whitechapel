import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";

export const getJackShortestPaths = createAsyncThunk(
  "paths/shortest",
  async ({ source, target }, { dispatch, getState }) => {
    return fetch(serverUrl + "/shortest/" + source + "/" + target).then((res) =>
      res.json()
    );
  }
);

export const getJackSimplePaths = createAsyncThunk(
  "paths/shortest",
  async ({ source, target, cutoff }, { dispatch, getState }) => {
    return fetch(
      serverUrl + "/simple/" + source + "/" + target + "/" + cutoff
    ).then((res) => res.json());
  }
);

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
  },
  extraReducers: {
    [getJackShortestPaths.fulfilled]: (state, { type, payload }) => {
      state.paths = payload;
      if (payload) {
        state.currentPathIdx = 0;
      }
      state.status = "success";
    },
    [getJackSimplePaths.fulfilled]: (state, { type, payload }) => {
      state.paths = payload;
      if (payload) {
        state.currentPathIdx = 0;
      }
      state.status = "success";
    },
  },
});

export const { nextPath, prevPath } = pathSlice.actions;
export default pathSlice.reducer;
