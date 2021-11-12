import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import ShortestPathState from "./ShortestPathState";
import "./OnSpotThunks";
import "./OnEdgeThunks";
const stateMachines = {
  INITIAL: "INITIAL",
  SHORTEST_PATH: "SHORTEST_PATH",
  CANDIDATE: "",
  DEGREE: "",
};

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
