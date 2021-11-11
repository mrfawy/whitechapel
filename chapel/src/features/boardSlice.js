import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";

export const getGraph = createAsyncThunk(
  "graph/get",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/board").then((res) => res.json());
  }
);

export const getGraphPolice = createAsyncThunk(
  "graph/getPolice",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/board/police").then((res) => res.json());
  }
);
export const getGraphJack = createAsyncThunk(
  "graph/getJack",
  async (input, { dispatch, getState }) => {
    return fetch(serverUrl + "/board/jack").then((res) => res.json());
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

    //police
    [getGraphPolice.fulfilled]: (state, { type, payload }) => {
      state.graph = payload;
      state.status = "success";
    },
    //jack
    [getGraphJack.fulfilled]: (state, { type, payload }) => {
      state.graph = payload;
      state.status = "success";
    },
  },
});

export default boardSlice.reducer;
