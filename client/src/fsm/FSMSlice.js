import { createSlice, createAsyncThunk } from "@reduxjs/toolkit";
import PlaceKillState from "./PlaceKillState";
import SearchSpotState from "./SearchSpotState";
import ShortestPathState from "./ShortestPathState";
import MincutState from "./MincutState";
import AlleyViewState from "./AlleyViewState";
import StartMoveState from "./StartMoveState";
import PlacePoliceState from "./PlacePoliceState";
import "./OnSpotThunks";
import "./OnEdgeThunks";
import JackTurnState from "./JackTurnState";
const stateMachines = {
  INITIAL: "INITIAL",
  SHORTEST_PATH: "SHORTEST_PATH",
  CANDIDATE: "",
  DEGREE: "",
};

export const START_MOVE_STATE = new StartMoveState();
export const MINCUT_STATE = new MincutState();
export const SHORTEST_PATH_STATE = new ShortestPathState();
export const SEARCH_SPOT_STATE = new SearchSpotState();
export const ALLEY_VIEW_STATE = new AlleyViewState();
export const PLACE_KILL_STATE = new PlaceKillState();
export const PLACE_POLICE = new PlacePoliceState();
export const JACK_TURN_STATE = new JackTurnState();

export const changeCurrentState = createAsyncThunk(
  "search/clue",
  async (payload, { dispatch, getState }) => {
    const state = getState().FSM;
    if ("onStateExit" in state.currentState) {
      state.currentState.onStateExit({ dispatch, getState });
    }
    dispatch(setCurrentState(payload));
    if ("onStateEnter" in state.currentState) {
      payload.onStateEnter({ dispatch, getState });
    }
  }
);
//finite state machine (FSM)
export const FSMSlice = createSlice({
  name: "FSM",
  initialState: {
    currentState: START_MOVE_STATE,
    stack: [],
  },
  reducers: {
    enterSubState: (state, { type, payload }) => {
      state.stack.push(state.currentState);
      state.currentState = payload;
      console.log("Entering substate");
      if ("onStateEnter" in state.currentState) {
        state.currentState.onStateEnter();
      }
    },
    exitSubState: (state, { type, payload }) => {
      if ("onStateExit" in state.currentState) {
        state.currentState.onStateExit();
      }
      state.currentState = state.stack.pop();
    },
    setCurrentState: (state, { type, payload }) => {
      state.currentState = payload;
    },
  },
  extraReducers: {},
});

export const { setCurrentState, enterSubState, exitSubState } =
  FSMSlice.actions;
export default FSMSlice.reducer;
