import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import shortestPathState from "./shortestPathState";
const stateMachines = {
  INITIAL: "INITIAL",
  SHORTEST_PATH: "SHORTEST_PATH",
  CANDIDATE: "",
  DEGREE: "",
};

const shortest = shortestPathState();
const getState = (st) => {
  switch (st) {
    case stateMachines.SHORTEST_PATH: {
      return shortest;
    }
  }
};

//finite state machine (FSM)
export const FSMSlice = createSlice({
  name: "FSM",
  initialState: {
    currentState: stateMachines.SHORTEST_PATH,
  },
  reducers: {
    onSpotClick(state, { type, payload }) {
      console.log("reducer here");
      getState(state.currentState).onSpotClick(payload);
    },
    onEdgeClick(state, { type, payload }) {
      getState(state.currentState).onEdgeClick(payload);
    },
  },
  extraReducers: {},
});

export const { onSpotClick, onEdgeClick } = FSMSlice.actions;
export default FSMSlice.reducer;
