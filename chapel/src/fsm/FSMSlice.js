import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import ShortestPathState from "./ShortestPathState";
const stateMachines = {
  INITIAL: "INITIAL",
  SHORTEST_PATH: "SHORTEST_PATH",
  CANDIDATE: "",
  DEGREE: "",
};

export const onSpotClick = createAsyncThunk(
  "next/normal",
  async (input, { dispatch, getState }) => {
    const state = getState().FSM.currentState;
    state.onSpotClick(input, { dispatch, getState });
  }
);
export const onEdgeClick = createAsyncThunk(
  "next/normal",
  async (input, { dispatch, getState }) => {
    console.log("inside dispatch thunk");
    console.log(input);
  }
);

const SHORTEST_PATH_STATE = new ShortestPathState();
//finite state machine (FSM)
export const FSMSlice = createSlice({
  name: "FSM",
  initialState: {
    currentStateId: stateMachines.SHORTEST_PATH,
    currentState: SHORTEST_PATH_STATE,
  },
  reducers: {},
  extraReducers: {},
});

// export const { onSpotClick, onEdgeClick } = FSMSlice.actions;
export default FSMSlice.reducer;
