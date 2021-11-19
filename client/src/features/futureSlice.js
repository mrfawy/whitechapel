import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";
import { toggleFuture } from "../features/overlaySlice";
import { enterSubState, exitSubState, FUTURE_STATE } from "../fsm/FSMSlice";
export const getFuture = createAsyncThunk(
  "future/load",
  async ({ k }, { dispatch, getState }) => {
    const res = await fetch(serverUrl + "/future/" + k).then((res) =>
      res.json()
    );
    dispatch(toggleFuture());
    dispatch(enterSubState(FUTURE_STATE));
    return res;
  }
);

export const futureSlice = createSlice({
  name: "future",
  initialState: {
    futureList: null,
    status: null,
    currentFutureIdx: null,
  },
  reducers: {
    nextFuture(state) {
      console.log(state.futureList.length);
      state.currentFutureIdx =
        state.currentFutureIdx === state.futureList.length - 1
          ? 0
          : state.currentFutureIdx + 1;
    },
    prevFuture(state) {
      state.currentFutureIdx =
        state.currentFutureIdx === 0
          ? state.futureList.length - 1
          : state.currentFutureIdx - 1;
    },
  },
  extraReducers: {
    [getFuture.fulfilled]: (state, { type, payload }) => {
      state.futureList = payload;
      if (payload) {
        state.currentFutureIdx = 0;
      }
      state.status = "success";
    },
  },
});

export const { nextFuture, prevFuture } = futureSlice.actions;
export default futureSlice.reducer;
