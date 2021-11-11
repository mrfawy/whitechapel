import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";
export const reset = createAsyncThunk(
  "game/reset",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/reset").then((res) => res.json());
  }
);

export const candidateSlice = createSlice({
  name: "candidate",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {},
  extraReducers: {
    [getCandidate.pending]: (state, action) => {
      state.status = "pending";
    },
    [getCandidate.fulfilled]: (state, { type, payload }) => {
      state.data = payload;
      state.status = "success";
    },
    [getCandidate.rejected]: (state, payload) => {
      state.status = "failed";
    },
  },
});

export default candidateSlice.reducer;
