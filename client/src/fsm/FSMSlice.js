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
import FutureState from "./FutureState";

export const MINCUT_STATE = new MincutState();
export const SHORTEST_PATH_STATE = new ShortestPathState();
export const ALLEY_VIEW_STATE = new AlleyViewState();
export const FUTURE_STATE = new FutureState();

export const START_MOVE_STATE = new StartMoveState();
export const SEARCH_SPOT_STATE = new SearchSpotState();
export const PLACE_KILL_STATE = new PlaceKillState();
export const PLACE_POLICE_STATE = new PlacePoliceState();
export const JACK_TURN_STATE = new JackTurnState();

export const changeCurrentState = createAsyncThunk(
  "FSM/change",
  async (payload, { dispatch, getState }) => {
    const state = getState().FSM;
    if ("onStateExit" in state.currentState) {
      state.currentState.onStateExit({ dispatch, getState });
    }
    if ("onStateEnter" in payload) {
      payload.onStateEnter({ dispatch, getState });
    }
    dispatch(setCurrentState(payload));
  }
);
//finite state machine (FSM)
export const FSMSlice = createSlice({
  name: "FSM",
  initialState: {
    currentState: null,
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
