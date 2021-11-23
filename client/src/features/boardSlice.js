import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import { serverUrl } from "../config";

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
    setGraph: (state, { type, payload }) => {
      state.graph = payload;
    },
    setGraphJack: (state, { type, payload }) => {
      state.graphJack = payload;
    },
    setGraphPolice: (state, { type, payload }) => {
      state.graphPolice = payload;
    },
  },
  extraReducers: {},
});

export const {
  showBoth,
  showJack,
  showPolice,
  setGraph,
  setGraphJack,
  setGraphPolice,
} = boardSlice.actions;
export default boardSlice.reducer;
