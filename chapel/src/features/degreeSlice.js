import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";
export const getDegree = createAsyncThunk(
  "degree/get",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/degree").then((res) => res.json());
  }
);

export const degreeSlice = createSlice({
  name: "degree",
  initialState: {
    data: null,
    status: null,
  },
  reducers: {},
  extraReducers: {
    [getDegree.pending]: (state, action) => {
      state.status = "pending";
    },
    [getDegree.fulfilled]: (state, { type, payload }) => {
      state.data = payload;
      state.status = "success";
    },
    [getDegree.rejected]: (state, payload) => {
      state.status = "failed";
    },
  },
});

export default degreeSlice.reducer;
