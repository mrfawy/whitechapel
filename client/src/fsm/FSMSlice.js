import { createSlice } from "@reduxjs/toolkit";
import PlaceKillState from "./PlaceKillState";
import PlaceClueState from "./PlaceClueState";
import SearchEmptySpotState from "./SearchEmptySpotState";
import ShortestPathState from "./ShortestPathState";
import AlleyViewState from "./AlleyViewState";
import StateMoveState from "./StartMoveState";
import PlacePoliceState from "./PlacePoliceState";
import "./OnSpotThunks";
import "./OnEdgeThunks";
const stateMachines = {
  INITIAL: "INITIAL",
  SHORTEST_PATH: "SHORTEST_PATH",
  CANDIDATE: "",
  DEGREE: "",
};

export const SHORTEST_PATH_STATE = new ShortestPathState();
export const PLACE_POLICE = new PlacePoliceState();
export const PLACE_KILL_STATE = new PlaceKillState();
export const PLACE_Clue_STATE = new PlaceClueState();
export const SEARCH_EMPTY_SPOT_STATE = new SearchEmptySpotState();
export const ALLEY_VIEW_STATE = new AlleyViewState();

const START_MOVE_STATE = new StateMoveState();

//finite state machine (FSM)
export const FSMSlice = createSlice({
  name: "FSM",
  initialState: {
    currentState: START_MOVE_STATE,
  },
  reducers: {
    changeCurrentState: (state, { type, payload }) => {
      if ("onStateExit" in state) {
        state.currentState.onStateExit();
      }
      state.currentState = payload;
      console.log("switiching state");
      console.log(payload);
      if ("onStateEnter" in state) {
        state.currentState.onStateEnter();
      }
    },
  },
  extraReducers: {},
});

export const { changeCurrentState } = FSMSlice.actions;
export default FSMSlice.reducer;
