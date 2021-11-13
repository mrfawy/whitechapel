import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";
export const getAlley = createAsyncThunk(
  "alley/get",
  async ({ spot }, { dispatch, getState }) => {
    return fetch(serverUrl + "/alley/" + spot).then((res) => res.json());
  }
);

export const alleySlice = createSlice({
  name: "alley",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {},
  extraReducers: {
    [getAlley.fulfilled]: (state, { type, payload }) => {
      state.data = payload;
      state.status = "success";
    },
  },
});

export default alleySlice.reducer;

