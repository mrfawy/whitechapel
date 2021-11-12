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
    [getAlley.pending]: (state, action) => {
      state.status = "pending";
    },
    [getAlley.fulfilled]: (state, { type, payload }) => {
      state.data = payload;
      state.status = "success";
    },
    [getAlley.rejected]: (state, payload) => {
      state.status = "failed";
    },
  },
});

export default alleySlice.reducer;
