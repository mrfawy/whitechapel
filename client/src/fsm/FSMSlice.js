import { createSlice } from "@reduxjs/toolkit";
import PlaceKillState from "./PlaceKillState";
import PlaceClueState from "./PlaceClueState";
import SearchEmptySpotState from "./SearchEmptySpotState";
import ShortestPathState from "./ShortestPathState";
import AlleyViewState from "./AlleyViewState";
import "./OnSpotThunks";
import "./OnEdgeThunks";
const stateMachines = {
  INITIAL: "INITIAL",
  SHORTEST_PATH: "SHORTEST_PATH",
  CANDIDATE: "",
  DEGREE: "",
};

const SHORTEST_PATH_STATE = new ShortestPathState();
const PLACE_KILL_STATE = new PlaceKillState();
const PLACE_Clue_STATE = new PlaceClueState();
const SEARCH_EMPTY_SPOT_STATE = new SearchEmptySpotState();
const ALLEY_VIEW_STATE = new AlleyViewState();

//finite state machine (FSM)
export const FSMSlice = createSlice({
  name: "FSM",
  initialState: {
    currentStateId: stateMachines.SHORTEST_PATH,
    currentState: ALLEY_VIEW_STATE,
  },
  reducers: {},
  extraReducers: {},
});

// export const { onSpotClick, onEdgeClick } = FSMSlice.actions;
export default FSMSlice.reducer;
