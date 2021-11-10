import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";

export const getGraph = createAsyncThunk(
  "graph/get",
  async (input, { dispatch, getState }) => {
    return fetch("http://10.8.3.3:5000/board").then((res) => res.json());
  }
);

export const boardSlice = createSlice({
  name: "board",
  initialState: {
    graph: null,
    status: null,
  },
  reducers: {},
  extraReducers: {
    [getGraph.pending]: (state, action) => {
      state.status = "pending";
    },
    [getGraph.fulfilled]: (state, { type, payload }) => {
      state.graph = payload;
      state.status = "success";
    },
    [getGraph.rejected]: (state, payload) => {
      state.status = "failed";
    },
  },
});

export default boardSlice.reducer;
