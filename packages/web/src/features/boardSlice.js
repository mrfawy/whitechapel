import { createSlice } from "@reduxjs/toolkit";

export const boardSlice = createSlice({
  name: "board",
  initialState: {
    graph: null,
    graphPolice: null,
    graphJack: null,
    graphNav: null,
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
    showNav(state) {
      state.selectedGraph = state.graphNav;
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
    setGraphNav: (state, { type, payload }) => {
      state.graphNav = payload;
    },
  },
  extraReducers: {},
});

export const {
  showBoth,
  showJack,
  showPolice,
  showNav,
  setGraph,
  setGraphJack,
  setGraphPolice,
  setGraphNav,
} = boardSlice.actions;
export default boardSlice.reducer;
