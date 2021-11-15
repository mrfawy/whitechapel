import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";

export const getMincut = createAsyncThunk(
  "paths/mincut",
  async ({ source, target }, { dispatch, getState }) => {
    return fetch(serverUrl + "/mincut/" + source + "/" + target).then((res) =>
      res.json()
    );
  }
);

export const mincutSlice = createSlice({
  name: "mincut",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {},
  extraReducers: {
    [getMincut.fulfilled]: (state, { type, payload }) => {
      state.data = payload;
      state.status = "success";
    },
  },
});

export default mincutSlice.reducer;
