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
    graphPolice: null,
    graphJack: null,
    selectedGraph: null,
    status: null,
  },
  reducers: {
    showBoth(state) {
      state.selectedGraph = state.graph;
    },
    showJack(state) {
      state.selectedGraph = state.graphJack;
    },
    showPolice(state) {
      state.selectedGraph = state.graphPolice;
    },
  },
  extraReducers: {
    [getGraph.fulfilled]: (state, { type, payload }) => {
      state.graph = payload;
      state.status = "success";
    },
    [getGraph.rejected]: (state, payload) => {
      state.status = "failed";
    },

    //police
    [getGraphPolice.fulfilled]: (state, { type, payload }) => {
      state.graphPolice = payload;
      state.status = "success";
    },
    //jack
    [getGraphJack.fulfilled]: (state, { type, payload }) => {
      state.graphJack = payload;
      state.status = "success";
    },
  },
});

export const { showBoth, showJack, showPolice } = boardSlice.actions;
export default boardSlice.reducer;
