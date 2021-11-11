import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";
export const moveNormal = createAsyncThunk(
  "next/normal",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/next/normal").then((res) => res.json());
  }
);

export const moveAlley = createAsyncThunk(
  "next/alley",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/next/alley").then((res) => res.json());
  }
);
export const moveCoach = createAsyncThunk(
  "next/coach",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/next/coach").then((res) => res.json());
  }
);
export const moveNextSlice = createSlice({
  name: "moveNext",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {},
  extraReducers: {
    [moveNormal.fulfilled]: (state, { type, payload }) => {
      state.data = payload;
      state.status = "success";
    },
  },
});

export default moveNextSlice.reducer;
